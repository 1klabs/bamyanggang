// swift-tools-version: 6.0
import PackageDescription

let package = Package(
  name: "bamyanggang",
  platforms: [.macOS(.v15), .iOS(.v18)],  // iOS: only BamyanggangProtocol, for the iPhone app
  products: [
    .executable(name: "bamyanggang", targets: ["bamyanggang"]),
    .library(name: "BamyanggangServer", targets: ["BamyanggangServer"]),
    .library(name: "BamyanggangCore", targets: ["BamyanggangCore"]),
    .library(name: "BamyanggangProtocol", targets: ["BamyanggangProtocol"]),
  ],
  dependencies: [
    .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.31.6"),
    .package(url: "https://github.com/apple/swift-argument-parser", exact: "1.8.2"),
    .package(url: "https://github.com/hummingbird-project/hummingbird", exact: "2.25.1"),
  ],
  targets: [
    // KServe v2 / Open Inference Protocol types. No MLX dependency on purpose.
    .target(name: "BamyanggangProtocol"),

    // ONNX graph executor on MLX + stateful driving sessions.
    .target(
      name: "BamyanggangCore",
      dependencies: [.product(name: "MLX", package: "mlx-swift")]
    ),

    // KServe v2 HTTP server + engine; shared by the Mac app and the CLI.
    .target(
      name: "BamyanggangServer",
      dependencies: [
        "BamyanggangCore",
        "BamyanggangProtocol",
        .product(name: "MLX", package: "mlx-swift"),
        .product(name: "Hummingbird", package: "hummingbird"),
      ]
    ),

    // Headless CLI (serve / bench). The Mac app lives in App/ (see project.yml).
    .executableTarget(
      name: "bamyanggang",
      dependencies: [
        "BamyanggangServer",
        "BamyanggangCore",
        .product(name: "MLX", package: "mlx-swift"),
        .product(name: "ArgumentParser", package: "swift-argument-parser"),
        .product(name: "Hummingbird", package: "hummingbird"),
      ]
    ),

    .testTarget(name: "BamyanggangProtocolTests", dependencies: ["BamyanggangProtocol"]),
    .testTarget(
      name: "BamyanggangCoreTests",
      dependencies: ["BamyanggangCore", .product(name: "MLX", package: "mlx-swift")]
    ),
    .testTarget(
      name: "BamyanggangServerTests",
      dependencies: [
        "BamyanggangServer",
        "BamyanggangCore",
        "BamyanggangProtocol",
        .product(name: "Hummingbird", package: "hummingbird"),
      ]
    ),
  ]
)
