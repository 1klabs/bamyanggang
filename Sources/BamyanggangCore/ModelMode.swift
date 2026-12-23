import Foundation

/// How a model folder runs, as Settings names it.
public enum ModelMode: String, Codable, Sendable {
  case fp16
  case int8
  case neuralEngine

  /// Read from the folder's files, without loading the weights.
  public static func of(_ directory: URL) -> ModelMode {
    if NeuralModel.exists(in: directory) { return .neuralEngine }
    return (try? Quantization.of(directory)) == .int8 ? .int8 : .fp16
  }

  /// Whether the folder holds a whole model, of any kind.
  public static func isModel(_ directory: URL) -> Bool {
    let has = { (name: String) in FileManager.default.fileExists(atPath: directory.appending(path: name).path) }
    return has("graph.json") && (has("weights.safetensors") || NeuralModel.exists(in: directory))
  }
}
