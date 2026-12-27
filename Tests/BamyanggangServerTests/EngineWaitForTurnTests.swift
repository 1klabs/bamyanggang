import Foundation
import NIOCore
import Testing
@testable import BamyanggangCore
@testable import BamyanggangProtocol
@testable import BamyanggangServer

/// Builds a tiny 1-op stateful ONNX-style model (`outputs = x + state_s`, `next_state_s = outputs`) in a temp dir.
private func makeTinyModelDirectory() throws -> URL {
  let dir = FileManager.default.temporaryDirectory.appending(path: "bamyanggang-server-test-\(UUID().uuidString)")
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  let graph = #"""
  {
    "format": "bamyanggang.graph.v1",
    "metadata": {
      "model_name": "tiny-test",
      "model_checkpoint": "test/0",
      "output_slices": {"out": [0, 2]}
    },
    "inputs": [
      {"name": "x", "shape": [1, 2], "dtype": "float32"},
      {"name": "state_s", "shape": [1, 2], "dtype": "float32"}
    ],
    "outputs": [
      {"name": "outputs", "shape": [1, 2], "dtype": "float32"},
      {"name": "next_state_s", "shape": [1, 2], "dtype": "float32"}
    ],
    "nodes": [
      {"name": "add_0", "op": "Add", "domain": "", "inputs": ["x", "state_s"], "outputs": ["outputs"], "attrs": {}},
      {"name": "id_0", "op": "Identity", "domain": "", "inputs": ["outputs"], "outputs": ["next_state_s"], "attrs": {}}
    ]
  }
  """#
  try Data(graph.utf8).write(to: dir.appending(path: "graph.json"))
  // Empty safetensors file (`{}` header).
  let header = Data("{}".utf8)
  var raw = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
  raw.append(header)
  try raw.write(to: dir.appending(path: "weights.safetensors"))
  return dir
}

private func makeRequest(seq: Int, sequenceId: Int, start: Bool = false, end: Bool = false, values: [Float]) -> DecodedInferRequest {
  var params: [String: Parameter] = ["sequence_id": .int(sequenceId)]
  if start { params["sequence_start"] = .bool(true) }
  if end { params["sequence_end"] = .bool(true) }
  let input = InferInputTensor(name: "x", shape: [1, 2], datatype: .fp32, parameters: ["binary_data_size": .int(8)])
  let req = InferRequest(
    id: String(seq),
    parameters: params,
    inputs: [input],
    outputs: [RequestedOutput(name: "outputs", parameters: ["binary_data": .bool(true)])]
  )
  let bytes = values.withUnsafeBytes { Data($0) }
  return DecodedInferRequest(request: req, tensors: ["x": bytes])
}

private func decodeFloats(_ buf: inout ByteBuffer, headerLen: Int?) throws -> (header: InferResponse, floats: [Float]) {
  let len = try #require(headerLen)
  let rawHeader = buf.readBytes(length: len)
  let headerBytes = try #require(rawHeader)
  let resp = try JSONDecoder().decode(InferResponse.self, from: Data(headerBytes))
  let rawPayload = buf.readBytes(length: buf.readableBytes)
  let payload = try #require(rawPayload)
  let floats = payload.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
  return (resp, floats)
}

@Suite(.serialized) struct EngineWaitForTurnTests {
  @Test func reordersOutOfOrderFrameBeforeStepping() async throws {
    let dir = try makeTinyModelDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    let engine = try Engine(modelDirectory: dir)
    try await engine.warmup()

    // Frame 0 starts the sequence: state becomes [1, 2].
    var (b0, h0) = try await engine.inferEncoded(makeRequest(seq: 0, sequenceId: 7, start: true, values: [1, 2]),
                                                 client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    let r0 = try decodeFloats(&b0, headerLen: h0)
    #expect(r0.floats == [1, 2])
    #expect(r0.header.parameters?["history_frames"]?.int == 1)

    // Frame 2 arrives BEFORE frame 1 and parks in waitForTurn; frame 1 arrives next, runs first, then wakes frame 2.
    let task2 = Task {
      try await engine.inferEncoded(makeRequest(seq: 2, sequenceId: 7, values: [100, 200]),
                                    client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    }
    try await Task.sleep(for: .milliseconds(25))
    var (b1, h1) = try await engine.inferEncoded(makeRequest(seq: 1, sequenceId: 7, values: [10, 20]),
                                                 client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    var (b2, h2) = try await task2.value

    let r1 = try decodeFloats(&b1, headerLen: h1)
    let r2 = try decodeFloats(&b2, headerLen: h2)
    #expect(r1.floats == [11, 22])
    #expect(r1.header.parameters?["history_frames"]?.int == 2)
    #expect(r2.floats == [111, 222])
    #expect(r2.header.parameters?["history_frames"]?.int == 3)
  }

  @Test func sequenceStartSupersedesParkedWaiterWithoutContaminatingRestart() async throws {
    let dir = try makeTinyModelDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    let engine = try Engine(modelDirectory: dir)
    try await engine.warmup()

    _ = try await engine.inferEncoded(makeRequest(seq: 1, sequenceId: 9, start: true, values: [1, 1]),
                                      client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    // Park frame 5 from the old drive.
    let staleTask = Task { () -> Bool in
      do {
        _ = try await engine.inferEncoded(makeRequest(seq: 5, sequenceId: 9, values: [999, 999]),
                                          client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
        return false
      } catch InferError.staleFrame {
        return true
      }
    }
    try await Task.sleep(for: .milliseconds(25))

    // Restart the same sequence_id=9 with sequence_start=true.
    var (bNew, hNew) = try await engine.inferEncoded(makeRequest(seq: 1, sequenceId: 9, start: true, values: [3, 4]),
                                                     client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    let rNew = try decodeFloats(&bNew, headerLen: hNew)
    #expect(rNew.floats == [3, 4])
    #expect(rNew.header.parameters?["history_frames"]?.int == 1)

    // The parked frame from the old generation must have been rejected as stale, and seq=2 of the new drive must succeed cleanly.
    #expect(try await staleTask.value)
    var (bNext, hNext) = try await engine.inferEncoded(makeRequest(seq: 2, sequenceId: 9, values: [5, 6]),
                                                       client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    let rNext = try decodeFloats(&bNext, headerLen: hNext)
    #expect(rNext.floats == [8, 10])
    #expect(rNext.header.parameters?["history_frames"]?.int == 2)
  }

  @Test func rejectsOutOfOrderStaleFrame() async throws {
    let dir = try makeTinyModelDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    let engine = try Engine(modelDirectory: dir)
    try await engine.warmup()

    _ = try await engine.inferEncoded(makeRequest(seq: 10, sequenceId: 11, start: true, values: [1, 1]),
                                      client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    await #expect(throws: InferError.self) {
      _ = try await engine.inferEncoded(makeRequest(seq: 9, sequenceId: 11, values: [2, 2]),
                                        client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    }
  }

  @Test func nonFiniteAndSequenceEndAndEvictionAndCancellationAndServerHelpers() async throws {
    // 1. Server.zeroCopyData preserves exact readable storage without copying.
    #expect(Server.zeroCopyData(from: ByteBuffer()).isEmpty)
    var consumed = ByteBuffer(string: "prefix")
    consumed.moveReaderIndex(to: consumed.writerIndex)
    #expect(Server.zeroCopyData(from: consumed).isEmpty)
    var buf = ByteBuffer(string: "prefix")
    buf.moveReaderIndex(to: buf.writerIndex)
    buf.writeBytes((0..<256).map(UInt8.init))
    let zeroCopy = Server.zeroCopyData(from: buf)
    buf.withUnsafeReadableBytes { r in
      zeroCopy.withUnsafeBytes { z in
        #expect(z.count == r.count && z.baseAddress == r.baseAddress)
      }
    }

    let dir = try makeTinyModelDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    let engine = try Engine(modelDirectory: dir)
    try await engine.warmup()

    // 2. modelMetadata().platform matches model.backend.
    let meta = try await engine.modelMetadata()
    #expect(meta.platform == "mlx")

    // 3. non_finite response returns JSON (outHeaderLen == nil), history_frames == 0, and increments status.errors.
    var (nfBuf, nfHdr) = try await engine.inferEncoded(makeRequest(seq: 0, sequenceId: 20, start: true, values: [.nan, 1]),
                                                       client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    #expect(nfHdr == nil)
    let nfBytes = nfBuf.readBytes(length: nfBuf.readableBytes)
    let nfRaw = try #require(nfBytes)
    let nfResp = try JSONDecoder().decode(InferResponse.self, from: Data(nfRaw))
    #expect(nfResp.parameters?["non_finite"]?.bool == true)
    #expect(nfResp.parameters?["history_frames"]?.int == 0)
    #expect(nfResp.outputs.first?.shape == [1, 0])
    let st = await engine.serverStatus()
    #expect(st.errors == 1)

    // 4. sequence_end supersedes parked waiters on that sequence.
    _ = try await engine.inferEncoded(makeRequest(seq: 1, sequenceId: 21, start: true, values: [1, 1]),
                                      client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    let endWaiter = Task { () -> Bool in
      do {
        _ = try await engine.inferEncoded(makeRequest(seq: 5, sequenceId: 21, values: [2, 2]),
                                          client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
        return false
      } catch InferError.staleFrame { return true }
    }
    try await Task.sleep(for: .milliseconds(25))
    _ = try await engine.inferEncoded(makeRequest(seq: 2, sequenceId: 21, end: true, values: [1, 1]),
                                      client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    #expect(try await endWaiter.value)

    // 5. LRU eviction supersedes parked waiters so they cannot recreate a discarded session.
    _ = try await engine.inferEncoded(makeRequest(seq: 1, sequenceId: 30, start: true, values: [1, 1]),
                                      client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    _ = try await engine.inferEncoded(makeRequest(seq: 1, sequenceId: 31, start: true, values: [1, 1]),
                                      client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    let evictWaiter = Task { () -> Bool in
      do {
        _ = try await engine.inferEncoded(makeRequest(seq: 4, sequenceId: 30, values: [9, 9]),
                                          client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
        return false
      } catch InferError.staleFrame { return true }
    }
    try await Task.sleep(for: .milliseconds(25))
    // Touch seq 31 so seq 30 is oldest, then start seq 32 to evict seq 30 (maxSessions == 2).
    _ = try await engine.inferEncoded(makeRequest(seq: 2, sequenceId: 31, values: [1, 1]),
                                      client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    _ = try await engine.inferEncoded(makeRequest(seq: 1, sequenceId: 32, start: true, values: [1, 1]),
                                      client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    #expect(try await evictWaiter.value)

    // 6. Task cancellation unparks waiter immediately without advancing history.
    let cancelWaiter = Task { () -> Bool in
      do {
        _ = try await engine.inferEncoded(makeRequest(seq: 5, sequenceId: 32, values: [50, 50]),
                                          client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
        return false
      } catch is CancellationError { return true }
    }
    try await Task.sleep(for: .milliseconds(20))
    cancelWaiter.cancel()
    #expect(try await cancelWaiter.value)
    // Next sequential frame seq=2 must see untouched state [1, 1] -> [3, 4], not [51, 51].
    var (bCheck, hCheck) = try await engine.inferEncoded(makeRequest(seq: 2, sequenceId: 32, values: [2, 3]),
                                                         client: "test", bytesIn: 8, requestStartNs: 0, arriveMs: 0)
    let rCheck = try decodeFloats(&bCheck, headerLen: hCheck)
    #expect(rCheck.floats == [3, 4])
  }
}
