import XCTest

/// Drives the app through its main screens and saves a window screenshot of each, for review, the
/// README and marketing. Screenshots are XCTest attachments; Scripts/screenshots.sh exports them.
/// NTS_APPEARANCE=dark|light picks the appearance; NTS_BATCH_DIR is a folder of material folders for
/// the import-sheet and batch-queue shots (skipped when unset).
final class ScreenshotTour: XCTestCase {
    override func setUp() { continueAfterFailure = false }

    private var appearance: String { ProcessInfo.processInfo.environment["NTS_APPEARANCE"] ?? "dark" }
    private var batchDir: String? { ProcessInfo.processInfo.environment["NTS_BATCH_DIR"] }

    private func launch(_ arguments: [String]) -> XCUIApplication {
        let app = XCUIApplication()
        app.launchArguments = arguments + ["-NTSAppearance", appearance, "-NTSRecording", "YES", "-NTSReopenLastSession", "NO",
                                           "-NSQuitAlwaysKeepsWindows", "NO", "-AppleLanguages", "(en)"]
        app.launch()
        XCTAssertTrue(app.windows.firstMatch.waitForExistence(timeout: 15))
        return app
    }

    private func shoot(_ app: XCUIApplication, _ name: String, after seconds: TimeInterval = 3) {
        Thread.sleep(forTimeInterval: seconds)
        let attachment = XCTAttachment(screenshot: app.windows.firstMatch.screenshot())
        attachment.name = "\(name)-\(appearance)"
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    private func folders(_ names: [String]) -> String? {
        guard let dir = batchDir else { return nil }
        return names.map { "\(dir)/\($0)" }.joined(separator: ";")
    }

    func test1Welcome() {
        let app = launch([])
        shoot(app, "01-welcome")
        app.terminate()
    }

    func test2SideBySide() {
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
        let app = launch(["-NTSDemoOnLaunch", "YES", "-NTSLength", "standard", "-NTSBackend", "cpu", "-NTSTrainOnLaunch", "YES",
                          "-NTSViewMode", "wipe", "-NTSChannel", "albedo"])
        shoot(app, "04-training", after: 18)
        app.terminate()
    }

    func test5LitPreview() {
        let app = launch(["-NTSDemoOnLaunch", "YES", "-NTSViewMode", "lit"])
        shoot(app, "05-lit-preview", after: 8)
        app.terminate()
    }

    func test6Comparison() {
        let app = launch(["-NTSDemoOnLaunch", "YES", "-NTSChannel", "roughness", "-NTSViewMode", "sideBySide"])
        Thread.sleep(forTimeInterval: 10) // the BC and ASTC baselines encode in the background
        let inspector = app.scrollViews.allElementsBoundByIndex.max { $0.frame.minX < $1.frame.minX }
        inspector?.scroll(byDeltaX: 0, deltaY: -1400)
        shoot(app, "06-comparison", after: 2)
        app.terminate()
    }

    func test7ImportSheet() throws {
        guard let dir = batchDir else { throw XCTSkip("NTS_BATCH_DIR is not set") }
        let app = launch(["-NTSImportFolder", "\(dir)/Bay Doors"])
        XCTAssertTrue(app.sheets.firstMatch.waitForExistence(timeout: 10))
        shoot(app, "07-import", after: 2)
        app.terminate()
    }

    func test8BatchQueue() throws {
        guard let queue = folders(["Hull Plates", "Rusted Deck", "Bay Doors"]) else { throw XCTSkip("NTS_BATCH_DIR is not set") }
        let app = launch(["-NTSDemoOnLaunch", "YES", "-NTSQueueFolders", queue, "-NTSTrainAll", "YES", "-NTSBackend", "cpu",
                          "-NTSLength", "standard", "-NTSViewMode", "sideBySide", "-NTSChannel", "albedo"])
        shoot(app, "08-batch-queue", after: 30)
        app.terminate()
    }
}
