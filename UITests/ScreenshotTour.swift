import XCTest

/// Drives the app through its main screens and saves a window screenshot of each, for review
/// and for the README. Screenshots are XCTest attachments; with NTS_SCREENSHOT_DIR set (pass
/// TEST_RUNNER_NTS_SCREENSHOT_DIR to xcodebuild) they are also written there as PNG files.
/// NTS_APPEARANCE=dark|light picks the appearance. Scripts/screenshots.sh runs the tour.
final class ScreenshotTour: XCTestCase {
    override func setUp() { continueAfterFailure = false }

    private var appearance: String { ProcessInfo.processInfo.environment["NTS_APPEARANCE"] ?? "dark" }

    private func launch(_ arguments: [String]) -> XCUIApplication {
        let app = XCUIApplication()
        app.launchArguments = arguments + ["-NTSAppearance", appearance, "-NSQuitAlwaysKeepsWindows", "NO", "-AppleLanguages", "(en)"]
        app.launch()
        XCTAssertTrue(app.windows.firstMatch.waitForExistence(timeout: 15))
        return app
    }

    private func shoot(_ app: XCUIApplication, _ name: String, after seconds: TimeInterval = 3) {
        Thread.sleep(forTimeInterval: seconds)
        let shot = app.windows.firstMatch.screenshot()
        let attachment = XCTAttachment(screenshot: shot)
        attachment.name = "\(name)-\(appearance)"
        attachment.lifetime = .keepAlways
        add(attachment)
        if let dir = ProcessInfo.processInfo.environment["NTS_SCREENSHOT_DIR"] {
            try? shot.pngRepresentation.write(to: URL(fileURLWithPath: dir).appendingPathComponent("\(name)-\(appearance).png"))
        }
    }

    func test1Welcome() {
        let app = launch([])
        shoot(app, "01-welcome")
        app.terminate()
    }

    func test2DemoSideBySide() {
        let app = launch(["-NTSDemoOnLaunch", "YES", "-NTSChannel", "albedo", "-NTSViewMode", "sideBySide"])
        shoot(app, "02-side-by-side", after: 6)
        app.terminate()
    }

    func test3Difference() {
        let app = launch(["-NTSDemoOnLaunch", "YES", "-NTSChannel", "normal", "-NTSViewMode", "difference"])
        shoot(app, "03-difference", after: 6)
        app.terminate()
    }

    func test4Training() {
        let app = launch(["-NTSDemoOnLaunch", "YES", "-NTSLength", "standard", "-NTSBackend", "cpu", "-NTSTrainOnLaunch", "YES", "-NTSViewMode", "wipe", "-NTSChannel", "albedo"])
        shoot(app, "04-training", after: 14)
        app.terminate()
    }
}
