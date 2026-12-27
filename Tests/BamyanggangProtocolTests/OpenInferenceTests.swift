import Foundation
import Testing
@testable import BamyanggangProtocol
#if BAMYANGGANG_SERVER_TESTS
import NIOCore
@testable import BamyanggangServer
#endif

private func binaryBody(_ request: InferRequest, _ blobs: [Data]) throws -> (Data, Int) {
  let header = try JSONEncoder().encode(request)
  return (blobs.reduce(header, +), header.count)
}

// The standalone protocol test target links only BamyanggangProtocol. Enable
// BAMYANGGANG_SERVER_TESTS when building this file with the server and NIO.
#if BAMYANGGANG_SERVER_TESTS
@Test func emptyRequestBufferHasEmptyBody() {
  #expect(Server.zeroCopyData(from: ByteBuffer()).isEmpty)
  var consumed = ByteBuffer(string: "prefix")
  consumed.moveReaderIndex(to: consumed.writerIndex)
  #expect(Server.zeroCopyData(from: consumed).isEmpty)
}

private func requestBody(_ bytes: Data) -> Data {
  var buffer = ByteBuffer(string: "prefix")
  buffer.moveReaderIndex(to: buffer.writerIndex)
  buffer.writeBytes(bytes)
  let body = Server.zeroCopyData(from: buffer)
  buffer.withUnsafeReadableBytes { readable in
    body.withUnsafeBytes { raw in
      #expect(raw.count == readable.count)
      #expect(raw.baseAddress == readable.baseAddress)
    }
  }
  return body
}
#else
private func requestBody(_ bytes: Data) -> Data {
  (Data([0xff]) + bytes).dropFirst()
}
#endif

@Test func binaryTensorRetainsRequestStorage() throws {
  let image = Data((0..<256).map(UInt8.init))
  let meta = TensorMetadata(name: "img", datatype: .uint8, shape: [1, image.count])
  func decode() throws -> DecodedInferRequest {
    let req = InferRequest(id: "7", parameters: ["sequence_id": .int(42), "binary_data_output": .bool(true)], inputs: [
      InferInputTensor(name: meta.name, shape: meta.shape, datatype: meta.datatype, parameters: ["binary_data_size": .int(image.count)]),
    ])
    let (bytes, headerLength) = try binaryBody(req, [image])
    let body = requestBody(bytes)
    let decoded = try DecodedInferRequest.decode(body: body, headerLength: headerLength)
    let tensor = try decoded.tensor(meta)
    body.withUnsafeBytes { raw in
      tensor.withUnsafeBytes { slice in
        #expect(slice.baseAddress == raw.baseAddress?.advanced(by: headerLength))
      }
    }
    return decoded
  }

  let decoded = try decode()
  #expect(decoded.request.id == "7")
  #expect(decoded.request.parameters?["sequence_id"]?.int == 42)
  #expect(decoded.wantsBinary("outputs"))
  #expect(try decoded.tensor(meta) == image)
}

@Test func decodesBinaryTensorsInDeclaredOrder() throws {
  let img = Data((0..<12).map(UInt8.init))
  let floats: [Float] = [1, -2.5]
  let floatBytes = floats.withUnsafeBufferPointer { Data(buffer: $0) }
  let req = InferRequest(id: "7", parameters: ["sequence_id": .int(42), "sequence_start": .bool(true)], inputs: [
    InferInputTensor(name: "img", shape: [1, 3, 4], datatype: .uint8, parameters: ["binary_data_size": .int(12)]),
    InferInputTensor(name: "action_t", shape: [1, 2], datatype: .fp32, parameters: ["binary_data_size": .int(8)]),
  ], outputs: [RequestedOutput(name: "outputs", parameters: ["binary_data": .bool(true)])])
  let (body, headerLen) = try binaryBody(req, [img, floatBytes])

  let decoded = try DecodedInferRequest.decode(body: body, headerLength: headerLen)
  #expect(decoded.request.parameters?["sequence_id"]?.int == 42)
  #expect(decoded.request.parameters?["sequence_start"]?.bool == true)
  #expect(try decoded.tensor(TensorMetadata(name: "img", datatype: .uint8, shape: [1, 3, 4])) == img)
  #expect(try decoded.floats(TensorMetadata(name: "action_t", datatype: .fp32, shape: [1, 2])) == floats)
  #expect(decoded.wantsBinary("outputs"))
}

@Test func decodesJsonData() throws {
  let req = InferRequest(inputs: [InferInputTensor(name: "action_t", shape: [1, 2], datatype: .fp32, data: [0.25, 0.5])])
  let decoded = try DecodedInferRequest.decode(body: try JSONEncoder().encode(req), headerLength: nil)
  #expect(try decoded.floats(TensorMetadata(name: "action_t", datatype: .fp32, shape: [1, 2])) == [0.25, 0.5])
  #expect(!decoded.wantsBinary("outputs"))
}

@Test func rejectsSizeAndShapeMismatches() throws {
  let req = InferRequest(inputs: [
    InferInputTensor(name: "img", shape: [1, 4], datatype: .uint8, parameters: ["binary_data_size": .int(4)]),
  ])
  let (body, headerLen) = try binaryBody(req, [Data(count: 4)])
  let decoded = try DecodedInferRequest.decode(body: body, headerLength: headerLen)
  #expect(throws: InferError.shapeMismatch(name: "img", expected: [1, 8], got: [1, 4])) {
    try decoded.tensor(TensorMetadata(name: "img", datatype: .uint8, shape: [1, 8]))
  }
  #expect(throws: InferError.trailingBytes(2)) {
    try DecodedInferRequest.decode(body: body + Data(count: 2), headerLength: headerLen)
  }
  #expect(throws: InferError.binarySizeMismatch(name: "img", expected: 4, got: 3)) {
    try DecodedInferRequest.decode(body: body.dropLast(), headerLength: headerLen)
  }
}

@Test func sequenceIdAcceptsStrings() throws {
  let json = #"{"parameters":{"sequence_id":"123"},"inputs":[]}"#
  let decoded = try DecodedInferRequest.decode(body: Data(json.utf8), headerLength: nil)
  #expect(decoded.request.parameters?["sequence_id"]?.int == 123)
}

@Test func encodesBinaryOutputAfterHeader() throws {
  let values: [Float] = [1, 2, 3]
  let response = InferResponse(modelName: "m", id: "1", parameters: ["history_frames": .int(3)],
                               outputs: [InferOutputTensor(name: "outputs", shape: [1, 3], datatype: .fp32)])
  let (body, headerLen) = try InferResponseEncoder.encode(response, binary: ["outputs": values])
  let headerLength = try #require(headerLen)
  let header = try JSONDecoder().decode(InferResponse.self, from: body.prefix(headerLength))
  #expect(header.outputs[0].parameters?["binary_data_size"]?.int == 12)
  let tail = body.dropFirst(headerLength)
  #expect(tail.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } == values)
}


@Test func serverStatusRoundTrips() throws {
  let status = ServerStatus(modelName: "m", modelCheckpoint: "c", backend: "mlx", ready: true, uptimeSeconds: 12.5,
                            requests: 3, errors: 0, bytesIn: 10, bytesOut: 2, lastClient: "10.47.0.1",
                            secondsSinceLastRequest: 0.1, historyFrames: 3, inferP50Ms: 25, inferP99Ms: 27,
                            recentLatencyMs: [25, 26],
                            thermal: ThermalStatus(socTempC: 61.5, socMaxTempC: 70, batteryTempC: nil, pressure: .moderate,
                                                   events: [ThermalEvent(uptimeSeconds: 10, pressure: .moderate,
                                                                         socMaxTempC: 98, servingSeconds: 600)]))
  let json = try JSONEncoder().encode(status)
  #expect(String(decoding: json, as: UTF8.self).contains("\"uptime_s\":12.5"))
  #expect(try JSONDecoder().decode(ServerStatus.self, from: json) == status)
}


@Test func compactStatusFitsBluetoothAndRoundTrips() throws {
  let events: [ThermalEvent] = (0..<6).map { i in
    let pressure: ThermalPressure = i % 2 == 0 ? .moderate : .nominal
    let serving: Double? = i == 5 ? nil : 300
    return ThermalEvent(uptimeSeconds: Double(i * 60), pressure: pressure, socMaxTempC: 99, servingSeconds: serving)
  }
  let thermal = ThermalStatus(socTempC: 88.25, socMaxTempC: 101.5, batteryTempC: nil, pressure: .heavy, events: events)
  let latencies: [Double] = (0..<120).map { 20 + Double($0) / 4 }
  let status = ServerStatus(modelName: "Cinque Terre Model v2", modelCheckpoint: String(repeating: "c", count: 100),
                            backend: "mlx", ready: true, uptimeSeconds: 12.5, requests: 1_000_000, errors: 1,
                            bytesIn: 5_000_000_000, bytesOut: 2, lastClient: "10.47.0.1", secondsSinceLastRequest: 0.5,
                            historyFrames: 718, inferP50Ms: 25.5, inferP99Ms: 27.25, recentLatencyMs: latencies,
                            thermal: thermal)
  let data = status.compactEncoded()
  #expect(data.count <= ServerStatus.compactMaxBytes)
  let back = try ServerStatus(compact: data)
  #expect(back.requests == status.requests && back.bytesIn == status.bytesIn && back.uptimeSeconds == status.uptimeSeconds)
  #expect(back.modelName == status.modelName && back.lastClient == status.lastClient && back.inferP99Ms == 27.25)
  #expect(back.recentLatencyMs == Array(latencies.suffix(100)))
  let t = try #require(back.thermal)
  #expect(t.pressure == .heavy && t.socMaxTempC == 101.5 && t.batteryTempC == nil)
  #expect(t.events == Array(events.suffix(4)))
}

@Test func rejectsHostileRequestsWithoutTrapping() throws {
  func decode(_ inputs: [InferInputTensor], blob: Data = Data()) throws {
    let (body, headerLen) = try binaryBody(InferRequest(inputs: inputs), [blob])
    _ = try DecodedInferRequest.decode(body: body, headerLength: headerLen)
  }
  #expect(throws: InferError.badShape(name: "x", shape: [-4])) {
    try decode([InferInputTensor(name: "x", shape: [-4], datatype: .uint8, parameters: ["binary_data_size": .int(-4)])])
  }
  #expect(throws: InferError.badShape(name: "x", shape: [1 << 32, 1 << 32])) {
    try decode([InferInputTensor(name: "x", shape: [1 << 32, 1 << 32], datatype: .uint8, parameters: ["binary_data_size": .int(0)])])
  }
  #expect(throws: InferError.badValue(name: "x", value: 1e10)) {
    try decode([InferInputTensor(name: "x", shape: [1], datatype: .int32, data: [1e10])])
  }
  #expect(throws: InferError.badValue(name: "x", value: 1e300)) {
    try decode([InferInputTensor(name: "x", shape: [1], datatype: .uint8, data: [1e300])])
  }
  #expect(throws: InferError.duplicateInput("x")) {
    try decode([InferInputTensor(name: "x", shape: [1], datatype: .uint8, parameters: ["binary_data_size": .int(1)]),
                InferInputTensor(name: "x", shape: [4], datatype: .uint8, parameters: ["binary_data_size": .int(4)])],
               blob: Data(count: 5))
  }
}

@Test func compactDecoderRejectsCountsPastIntMax() throws {
  let status = ServerStatus(modelName: nil, modelCheckpoint: "", backend: "mlx", ready: true, uptimeSeconds: 1, requests: 1,
                            errors: 0, bytesIn: 0, bytesOut: 0, lastClient: nil, secondsSinceLastRequest: nil,
                            historyFrames: 0, inferP50Ms: nil, inferP99Ms: nil, recentLatencyMs: [], thermal: nil)
  var data = status.compactEncoded()
  data.replaceSubrange(10..<18, with: [UInt8](repeating: 0xFF, count: 8))  // requests, after version, flags, uptime
  #expect(throws: ServerStatus.CompactError.self) { try ServerStatus(compact: data) }
}

@Test func fastBinaryHeaderRoundTripsWithJSONDecoder() throws {
  for id: String? in [nil, "42", "req-\"quote\"\\slash\nline"] {
    for nonFinite in [false, true] {
      let count = nonFinite ? 0 : 2068
      let json = InferResponseEncoder.encodeDrivingBinaryHeader(
        modelName: "driving_policy",
        id: id,
        historyFrames: nonFinite ? 0 : 17,
        nonFinite: nonFinite,
        inferUs: 12345,
        arriveUs: 98,
        outputCount: count
      )
      let decoded = try JSONDecoder().decode(InferResponse.self, from: Data(json.utf8))
      #expect(decoded.modelName == "driving_policy")
      #expect(decoded.id == id)
      #expect(decoded.parameters?["history_frames"]?.int == (nonFinite ? 0 : 17))
      #expect(decoded.parameters?["non_finite"]?.bool == nonFinite)
      #expect(decoded.parameters?["infer_us"]?.int == 12345)
      #expect(decoded.parameters?["arrive_us"]?.int == 98)
      #expect(decoded.outputs.count == 1)
      #expect(decoded.outputs[0].shape == [1, count])
      #expect(decoded.outputs[0].datatype == .fp32)
      #expect(decoded.outputs[0].parameters?["binary_data_size"]?.int == count * 4)
    }
  }
}

@Test func fastHeaderMatchesJSONDecoderOnNumericEdgeCases() throws {
  // Distinct large/scientific integer sequence_ids must stay exact .int (never collapse to .double -> session 0).
  let cases: [(String, Int)] = [
    ("1e16", 10_000_000_000_000_000),
    ("2e16", 20_000_000_000_000_000),
    ("9007199254740993", 9_007_199_254_740_993),
    ("9007199254740995", 9_007_199_254_740_995),
  ]
  for (literal, expected) in cases {
    let json = #"{"parameters":{"sequence_id":\#(literal)},"inputs":[]}"#
    let decoded = try DecodedInferRequest.decode(body: Data(json.utf8), headerLength: nil)
    #expect(decoded.request.parameters?["sequence_id"] == .int(expected))
    #expect(decoded.request.parameters?["sequence_id"]?.int == expected)
  }
  // Malformed fractional or overflowing tensor shapes must be rejected, matching JSONDecoder.
  for badShape in ["[1, 4.9]", "[1, 9223372036854775808]", "[1, 1e30]"] {
    let json = #"{"inputs":[{"name":"x","datatype":"UINT8","shape":\#(badShape),"parameters":{"binary_data_size":4}}]}"#
    #expect(throws: DecodingError.self) {
      _ = try DecodedInferRequest.decode(body: Data(json.utf8), headerLength: json.utf8.count)
    }
  }
}
