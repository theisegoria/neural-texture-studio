import Foundation
import NeuralTextureKit

extension StudioModel {
    /// Documents with a trained (or opened) model, in sidebar order.
    var reportableDocuments: [MaterialDocument] { documents.filter { $0.model != nil } }

    /// One report record per trained material.
    func libraryRecords() -> [MaterialRecord] {
        reportableDocuments.compactMap { doc in
            guard let model = doc.model else { return nil }
            let baselines = BlockCompressionBaseline.Codec.allCases.compactMap { doc.baselines[$0] }
            return MaterialRecord(name: doc.name, model: model, report: doc.report, baselines: baselines,
                                  trainingSeconds: doc.trainingSeconds, backend: doc.trainingDevice,
                                  steps: doc.trainingSeconds == nil ? nil : doc.settings.steps)
        }
    }

    /// Writes the HTML report to `url` and a CSV with the same name alongside.
    func exportLibraryReport(to url: URL) {
        let csv = url.deletingPathExtension().appendingPathExtension("csv")
        do {
            try BatchReport.write(libraryRecords(), html: url, csv: csv)
            sounds.play(.exportComplete)
        } catch {
            errorMessage = "Couldn't write the report: \(error.localizedDescription)"
        }
    }
}
