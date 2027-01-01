import Testing
@testable import BamyanggangCore

@Suite struct CompiledArtifactTests {
  private let reference: [Float] = [1, 2, 3, 4, 8, 9, 0]
  private let slices: [String: [Int?]] = ["action": [0, 4], "hidden_state": [4, 6]]

  @Test func finiteOutputsUseTheOriginalSliceThreshold() throws {
    let matched = try ArtifactConverter.mismatchedSlices(reference, expected: reference, slices: slices, minimum: 0.99)
    #expect(matched.isEmpty)
    let reversed: [Float] = [4, 3, 2, 1, 8, 9, 0]
    let off = try ArtifactConverter.mismatchedSlices(reversed, expected: reference, slices: slices, minimum: 0.99)
    #expect(off == ["action"])
  }

  @Test func rejectsNonFinitePredictionsAndReferences() {
    for value in [Float.nan, Float.infinity, -Float.infinity] {
      for index in [0, 4, 6] {  // action, hidden state, outside the named slices
        var bad = reference
        bad[index] = value
        #expect(throws: CompiledArtifact.Failure.self) {
          _ = try ArtifactConverter.mismatchedSlices(bad, expected: reference, slices: slices, minimum: 0.99)
        }
        #expect(throws: CompiledArtifact.Failure.self) {
          _ = try ArtifactConverter.mismatchedSlices(reference, expected: bad, slices: slices, minimum: 0.99)
        }
      }
    }
  }
}
