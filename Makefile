# SwiftPM's `swift build` can't compile MLX's Metal shaders, so everything goes through
# xcodebuild. One-time: xcodebuild -downloadComponent MetalToolchain
XCFLAGS := -destination 'platform=macOS' -skipMacroValidation -skipPackagePluginValidation -quiet
PKG := -workspace .swiftpm/xcode/package.xcworkspace -derivedDataPath .build/xcode-pkg
CONFIG ?= Release
CLI := .build/xcode-pkg/Build/Products/$(CONFIG)/bamyanggang
APP := .build/xcode/Build/Products/$(CONFIG)/Bamyanggang.app

.PHONY: app dmg open install mobile phone cli serve bench test check-compat check-compat-static check-compat-full project clean

project:
	xcodegen generate

app: project
	xcodebuild build -project Bamyanggang.xcodeproj -scheme Bamyanggang -configuration $(CONFIG) -derivedDataPath .build/xcode $(XCFLAGS)

open: app
	open $(APP)

# The app `make app` built (or APP=), in a disk image as it is released. Needs dmgbuild (pip install dmgbuild).
DMG ?= .build/dmg/Bamyanggang.dmg
dmg:
	mkdir -p .build/dmg $(dir $(DMG))
	rm -f $(DMG)
	# 1x and 2x in one Retina TIFF; sips draws an SVG at its own size, so the 2x one is made twice as large
	sips -s format png packaging/dmg-background.svg --out .build/dmg/background.png >/dev/null
	sed '1s/width="600" height="400"/width="1200" height="800"/' packaging/dmg-background.svg > .build/dmg/background@2x.svg
	sips -s format png .build/dmg/background@2x.svg --out .build/dmg/background@2x.png >/dev/null
	tiffutil -cathidpicheck .build/dmg/background.png .build/dmg/background@2x.png -out .build/dmg/background.tiff
	dmgbuild -s packaging/dmg.py -D app=$(APP) -D background=.build/dmg/background.tiff Bamyanggang $(DMG)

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
	TEST_RUNNER_MLX_ENABLE_TF32=0 xcodebuild test $(PKG) -scheme bamyanggang-Package $(XCFLAGS)

# Cross-platform (<1s, Linux/macOS) static M1-M5 contract checks (mirrors .github/workflows/ci.yml)
check-compat-static:
	python3 tools/check_compat.py --static-only

# Fast (~2s, macOS) static M1-M5 compatibility contracts + offline Metal 3.2 / Metal 4.0 shader compilation
check-compat:
	python3 tools/check_compat.py

# Full Apple Silicon M1-M5 matrix: static + shaders + CLI + Native & Simulated M1-M4 tests + macOS app + iOS app
check-compat-full:
	python3 tools/check_compat.py --run-tests --with-app --with-mobile

clean:
	rm -rf .build
