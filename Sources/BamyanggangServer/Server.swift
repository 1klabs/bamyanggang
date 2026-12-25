import Foundation
import HTTPTypes
import Hummingbird
import Logging
import MLX
import NIOCore
import BamyanggangProtocol

public struct BamyanggangContext: RequestContext {
  public var coreContext: CoreRequestContextStorage
  public let remoteAddress: SocketAddress?

  public init(source: ApplicationRequestContextSource) {
    coreContext = .init(source: source)
    remoteAddress = source.channel.remoteAddress
  }
}

/// KServe v2 REST endpoints for a single stateful model.
public enum Server {
  static let maxBody = 4 << 20
  static let headerLength = HTTPField.Name(OpenInference.headerLengthField)!

  /// Runs until the surrounding task is cancelled. `onRunning` fires once the socket is bound.
  public static func run(engine: Engine, host: String, port: Int, logger: Logger,
                         onRunning: @escaping @Sendable () async -> Void = {}) async throws {
    // Keep the model wired like it would sit in a GPU's VRAM: MLX's buffers are pageable, and an
    // idle server would otherwise have its weights compressed or swapped out by the next drive.
    let wired = engine.residentBytes > 0 ? WiredMemoryTicket(size: engine.residentBytes, policy: WiredSumPolicy()) : nil
    if let wired {
      let limit = await wired.start()
      logger.info("wired memory limit \(limit >> 20) MB for \(engine.residentBytes >> 20) MB of model")
    }
    defer { if let wired { Task { _ = await wired.end() } } }

    try await engine.warmup()
    let thermals = Task(priority: .utility) { await engine.monitorThermals() }
    defer {
      thermals.cancel()
      Task { await engine.endStandBy() }
    }
    let app = Application(
      router: router(engine: engine),
      configuration: .init(address: .hostname(host, port: port), serverName: "bamyanggang"),
      onServerRunning: { _ in await onRunning() },
      logger: logger
    )
    try await app.run()
  }

  static func router(engine: Engine) -> Router<BamyanggangContext> {
    let router = Router(context: BamyanggangContext.self)

    router.get("/v2") { _, _ in
      try json(ServerMetadataResponse(name: "bamyanggang", version: "0.1.4", extensions: OpenInference.extensions))
    }
    router.get("/v2/health/live") { _, _ in HTTPResponse.Status.ok }
    router.get(RouterPath(ServerStatus.path)) { _, _ in try json(await engine.serverStatus()) }
    router.get("/v2/health/ready") { _, ctx in
      await engine.recordReady(client: ctx.remoteAddress?.ipAddress)
      return HTTPResponse.Status.ok
    }

    router.get("/v2/models/{model}") { _, ctx in
      try checkModel(ctx)
      let metadata = try json(await engine.modelMetadata())
      await engine.standByIfReadyWasAsked(client: ctx.remoteAddress?.ipAddress)
      return metadata
    }
    router.get("/v2/models/{model}/ready") { _, ctx in
      try checkModel(ctx)
      return HTTPResponse.Status.ok
    }

    router.post("/v2/models/{model}/infer") { request, ctx -> Response in
      try checkModel(ctx)
      let begin = DispatchTime.now().uptimeNanoseconds
      func ms() -> Double { Double(DispatchTime.now().uptimeNanoseconds - begin) / 1e6 }
      let body = Data(buffer: try await request.body.collect(upTo: maxBody))
      let arrive = ms()
      await engine.recordTraffic(in: body.count, out: 0)
      let headerLen = request.headers[headerLength].flatMap(Int.init)
      do {
        let decoded = try DecodedInferRequest.decode(body: body, headerLength: headerLen)
        let (response, binary) = try await engine.infer(decoded, client: ctx.remoteAddress?.ipAddress, arriveUs: Int(arrive * 1e3))
        let (out, outHeaderLen) = try InferResponseEncoder.encode(response, binary: binary)
        await engine.recordAnswer(out: out.count, step: Double(response.parameters?["infer_us"]?.int ?? 0) / 1e3, arrive: arrive, server: ms())
        var headers: HTTPFields = [.contentType: outHeaderLen == nil ? "application/json" : "application/octet-stream"]
        if let outHeaderLen { headers[headerLength] = String(outHeaderLen) }
        return Response(status: .ok, headers: headers, body: .init(byteBuffer: ByteBuffer(data: out)))
      } catch let e as InferError {
        await engine.recordError()
        return try json(ErrorResponse(e.description), status: .badRequest)
      } catch let e as DecodingError {
        await engine.recordError()
        return try json(ErrorResponse("malformed inference header: \(e)"), status: .badRequest)
      }
    }
    return router
  }

  private static func checkModel(_ ctx: BamyanggangContext) throws {
    guard ctx.parameters.get("model") == Engine.modelName else {
      throw HTTPError(.notFound, message: "unknown model, this server only serves '\(Engine.modelName)'")
    }
  }

  private static func json<T: Encodable>(_ value: T, status: HTTPResponse.Status = .ok) throws -> Response {
    Response(status: status, headers: [.contentType: "application/json"],
             body: .init(byteBuffer: ByteBuffer(data: try JSONEncoder().encode(value))))
  }
}
