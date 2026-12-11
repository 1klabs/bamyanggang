# SwiftPM's `swift build` can't compile MLX's Metal shaders, so everything goes through
# xcodebuild. One-time: xcodebuild -downloadComponent MetalToolchain
XCFLAGS := -destination 'platform=macOS' -skipMacroValidation -skipPackagePluginValidation -quiet
PKG := -workspace .swiftpm/xcode/package.xcworkspace -derivedDataPath .build/xcode-pkg
CONFIG ?= Release
CLI := .build/xcode-pkg/Build/Products/$(CONFIG)/bamyanggang
APP := .build/xcode/Build/Products/$(CONFIG)/Bamyanggang.app
# What the app says it is (MARKETING_VERSION), when set; project.yml's otherwise.
VERSION ?=
# Release builds: the keychain's Developer ID Application, else ad hoc (-).
SIGN_IDENTITY ?= $(or $(shell security find-identity -v -p codesigning 2>/dev/null | sed -n 's/.*"\(Developer ID Application: .*\)"/\1/p' | head -1),-)
RELEASE_APP := .build/Bamyanggang.app
DMG := .build/bamyanggang.dmg

.PHONY: app signed-app dmg open install mobile phone cli serve bench test project clean

project:
	xcodegen generate

# Apple silicon only: MLX runs on nothing else.
app: project
	xcodebuild build -project Bamyanggang.xcodeproj -scheme Bamyanggang -configuration $(CONFIG) -derivedDataPath .build/xcode $(XCFLAGS) \
		ARCHS=arm64 $(if $(VERSION),MARKETING_VERSION=$(VERSION))

# The app as released, copied out of the build and signed with SIGN_IDENTITY: a Developer ID signs with the
# hardened runtime and a timestamp, as notarization wants; ad hoc runs only where the quarantine is cleared.
signed-app: app
	rm -rf $(RELEASE_APP)
	ditto $(APP) $(RELEASE_APP)
	case "$(SIGN_IDENTITY)" in "Developer ID Application:"*) opts="--options runtime --timestamp" ;; *) opts= ;; esac; \
	find $(RELEASE_APP)/Contents \( -name '*.framework' -o -name '*.dylib' \) -prune -exec codesign --force $$opts --sign "$(SIGN_IDENTITY)" {} + && \
	codesign --force $$opts --sign "$(SIGN_IDENTITY)" $(RELEASE_APP)
	codesign --verify --strict $(RELEASE_APP)

# signed-app's app in a disk image beside a link to Applications (tools/dmg.py; pip install dmgbuild), signed as
# the app is. No build of its own, so CI can staple the notarized app in between: make signed-app dmg.
dmg:
	rm -f $(DMG)
	# The window's arrow, drawn from .github/files/dmg-background.svg at 1x and 2x into one Retina TIFF (sips reads SVG).
	sips -s format png .github/files/dmg-background.svg --out .build/dmg-background.png >/dev/null
	sips -s format png -z 640 1080 .github/files/dmg-background.svg --out .build/dmg-background@2x.png >/dev/null
	tiffutil -cathidpicheck .build/dmg-background.png .build/dmg-background@2x.png -out .build/dmg-background.tiff
	dmgbuild -s tools/dmg.py -D app=$(RELEASE_APP) -D background=.build/dmg-background.tiff Bamyanggang $(DMG)
	id=$$(codesign -dvv $(RELEASE_APP) 2>&1 | sed -n 's/^Authority=//p' | head -1); \
	if [ -n "$$id" ]; then codesign --timestamp --sign "$$id" $(DMG); fi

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
