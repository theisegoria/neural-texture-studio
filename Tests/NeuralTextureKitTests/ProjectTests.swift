import Foundation
@testable import NeuralTextureKit
import Testing

@Suite struct ProjectTests {
    func scratch() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "NTSProjectTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    func sampleFile(folder: URL) -> ProjectFile {
        var settings = cpuSettings(steps: 1234, seed: 42)
        settings.roleWeights = [.normal: 2, .height: 0.5]
        let sources = [ChannelSource(url: folder.appending(path: "M_BaseColor.png"), role: .albedo),
                       ChannelSource(url: folder.appending(path: "M_Normal.png"), role: .normal, flipGreen: true),
                       ChannelSource(url: folder.appending(path: "M_Extra.png"), role: nil)]
        return ProjectFile(materials: [
            .init(name: "Trained", folderPath: folder.path, sources: sources, settings: settings, length: .thorough,
                  trainingDevice: "CPU", trainingSeconds: 12.5),
            .init(name: "Demo", folderPath: nil, sources: [], settings: TrainingSettings(), isDemo: true),
        ], selectedMaterial: 1, view: .init(viewMode: "wipe", channel: .normal, mip: 2, differenceGain: 16, showInspector: false))
    }

    @Test func packageRoundTrips() throws {
        let dir = try scratch()
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = sampleFile(folder: dir.appending(path: "Material"))
        let samples = [TrainingSample(step: 10, loss: 0.5),
                       TrainingSample(step: 20, loss: 0.25, psnr: 31.5, rolePSNR: [.albedo: 33, .normal: 30])]
        let report = QualityReport.measure(model: Trained.model, against: Trained.target)
        let package = ProjectPackage(file: file, models: [0: Trained.model], histories: [0: ProjectHistory(samples: samples, report: report)])
        let url = dir.appending(path: "Test.\(ProjectFile.fileExtension)")
        try package.write(to: url)

        let back = try ProjectPackage.read(from: url)
        #expect(back.file == file)
        #expect(back.file.materials[0].sources[1].flipGreen)
        #expect(back.file.materials[0].settings.roleWeights[.normal] == 2)
        #expect(back.models.keys.sorted() == [0])
        #expect(NTEXFormat.encode(back.models[0]!) == Trained.file)
        #expect(back.histories[0]?.samples == samples)
        #expect(back.histories[0]?.samples[1].rolePSNR[.normal] == 30)
        #expect(back.histories[0]?.report?.meanPSNR() == report.meanPSNR())
        #expect(back.histories[1] == nil)

        // Saving over an existing package replaces it (material 0 loses its model).
        try ProjectPackage(file: file).write(to: url)
        let again = try ProjectPackage.read(from: url)
        #expect(again.models.isEmpty && again.histories.isEmpty)
        let leftovers = try FileManager.default.contentsOfDirectory(atPath: dir.path).filter { $0.hasPrefix(".") }
        #expect(leftovers.isEmpty)
    }

    @Test func missingSourcesAreDetectedNotFatal() throws {
        let dir = try scratch()
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = sampleFile(folder: dir.appending(path: "Gone"))
        #expect(!ProjectPackage.sourcesExist(file.materials[0]))
        let url = dir.appending(path: "Missing.\(ProjectFile.fileExtension)")
        try ProjectPackage(file: file, models: [0: Trained.model]).write(to: url)
        let back = try ProjectPackage.read(from: url)
        #expect(back.models[0]?.name == Trained.model.name)
    }

    @Test func rejectsNonProjectsAndNewerFormats() throws {
        let dir = try scratch()
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(throws: ProjectError.self) { try ProjectPackage.read(from: dir) }
        try Data(#"{"formatVersion": 99, "materials": []}"#.utf8).write(to: dir.appending(path: "project.json"))
        #expect(throws: ProjectError.self) { try ProjectPackage.read(from: dir) }
    }

    @Test func samplesDecodeWithoutRolePSNR() throws {
        let old = try JSONDecoder().decode(TrainingSample.self, from: Data(#"{"step": 5, "loss": 0.1}"#.utf8))
        #expect(old == TrainingSample(step: 5, loss: 0.1))
    }
}
