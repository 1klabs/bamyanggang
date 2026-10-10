# SwiftPM's `swift build` can't compile MLX's Metal shaders, so everything goes through
# xcodebuild. One-time: xcodebuild -downloadComponent MetalToolchain
XCFLAGS := -destination 'platform=macOS' -skipMacroValidation -skipPackagePluginValidation -quiet
PKG := -workspace .swiftpm/xcode/package.xcworkspace -derivedDataPath .build/xcode-pkg
CONFIG ?= Release
CLI := .build/xcode-pkg/Build/Products/$(CONFIG)/bamyanggang
APP := .build/xcode/Build/Products/$(CONFIG)/Bamyanggang.app

.PHONY: app open cli serve bench test project clean

project:
	xcodegen generate

app: project
	xcodebuild build -project Bamyanggang.xcodeproj -scheme Bamyanggang -configuration $(CONFIG) -derivedDataPath .build/xcode $(XCFLAGS)

open: app
	open $(APP)

cli:
	xcodebuild build $(PKG) -scheme bamyanggang -configuration $(CONFIG) $(XCFLAGS)

serve: cli
	$(CLI) serve $(ARGS)

bench: cli
	$(CLI) bench $(ARGS)

test:
	xcodebuild test $(PKG) -scheme bamyanggang-Package $(XCFLAGS)

clean:
	rm -rf .build
