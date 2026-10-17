# SwiftPM's `swift build` can't compile MLX's Metal shaders, so everything goes through
# xcodebuild. One-time: xcodebuild -downloadComponent MetalToolchain
XCFLAGS := -destination 'platform=macOS' -skipMacroValidation -skipPackagePluginValidation -quiet
PKG := -workspace .swiftpm/xcode/package.xcworkspace -derivedDataPath .build/xcode-pkg
CONFIG ?= Release
CLI := .build/xcode-pkg/Build/Products/$(CONFIG)/bamyanggang
APP := .build/xcode/Build/Products/$(CONFIG)/Bamyanggang.app

.PHONY: app open install mobile phone cli serve bench test project clean

project:
	xcodegen generate

app: project
	xcodebuild build -project Bamyanggang.xcodeproj -scheme Bamyanggang -configuration $(CONFIG) -derivedDataPath .build/xcode $(XCFLAGS)

open: app
	open $(APP)

# /Applications/Bamyanggang.app, restarted from there
install: app
	-osascript -e 'quit app "Bamyanggang"'
	while pgrep -x Bamyanggang >/dev/null; do sleep 0.5; done
	rm -rf /Applications/Bamyanggang.app
	ditto $(APP) /Applications/Bamyanggang.app
	open /Applications/Bamyanggang.app

# iPhone / CarPlay dashboard, for the simulator (device builds: open the project in Xcode and pick a team)
mobile: project
	xcodebuild build -project Bamyanggang.xcodeproj -scheme BamyanggangMobile -configuration $(CONFIG) -derivedDataPath .build/xcode \
		-destination 'generic/platform=iOS Simulator' -skipMacroValidation -skipPackagePluginValidation -quiet

# iPhone dashboard on your own phone, without the CarPlay entitlement (it needs Apple's grant first;
# everything but CarPlay works). make phone TEAM=<team id> DEVICE=<name or id from `xcrun devicectl list devices`>
phone: project
	xcodebuild build -project Bamyanggang.xcodeproj -scheme BamyanggangMobile -configuration $(CONFIG) -derivedDataPath .build/xcode \
		-destination 'generic/platform=iOS' -allowProvisioningUpdates DEVELOPMENT_TEAM=$(TEAM) CODE_SIGN_ENTITLEMENTS=Mobile/NoCarPlay.entitlements \
		-skipMacroValidation -skipPackagePluginValidation -quiet
	xcrun devicectl device install app --device "$(DEVICE)" .build/xcode/Build/Products/$(CONFIG)-iphoneos/BamyanggangMobile.app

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
