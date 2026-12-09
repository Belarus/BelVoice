package org.alex73.belvoice.ttscorpus.statistics;

import com.google.gson.Gson;
import org.alex73.belvoice.ttscorpus.model.SentenceData;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.knowm.xchart.XYChart;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class CorpusChartTest {
    private static final Gson GSON = new Gson();

    @Test
    void buildsStackedReliabilityAndSavesSeparateFiles(@TempDir Path tempDir) throws Exception {
        List<SentenceData> rows = List.of(
                new SentenceData("g1", "мама", "m a m a", null, null, "ma;am;ma", "mam;ama", "r1"),
                new SentenceData("g1", "мама мыла", "m a m a m y l a", null, null, "ma;am;ma;my;yl;la", "mam;ama", "r1;r2"),
                new SentenceData("g1", "мама", "m a m a", null, null, "ma;am;ma", "mam;ama", null)
        );
        Path tsv = tempDir.resolve("corpus.tsv");
        SentenceData.writeTsv(tsv, rows);

        Path outputPrefix = tempDir.resolve("stats/chart.png");
        List<CorpusChart.SavedFiles> saved = CorpusChart.saveCharts(tsv, outputPrefix);
        assertEquals(3, saved.size());

        Path diphonesPng = tempDir.resolve("stats/chart-diphones.png");
        Path diphonesJson = tempDir.resolve("stats/chart-diphones.json");
        Path triphonesPng = tempDir.resolve("stats/chart-triphones.png");
        Path triphonesJson = tempDir.resolve("stats/chart-triphones.json");
        Path rulesPng = tempDir.resolve("stats/chart-rules.png");
        Path rulesJson = tempDir.resolve("stats/chart-rules.json");

        for (Path p : List.of(diphonesPng, diphonesJson, triphonesPng, triphonesJson, rulesPng, rulesJson)) {
            assertTrue(Files.exists(p), "Expected file to exist: " + p);
            assertTrue(Files.size(p) > 0, "Expected non-empty file: " + p);
        }

        // Дыфоны: ma=6 (5+), am=3 (2..4), my=1 (1), yl=1 (1), la=1 (1) -> усяго 5, усяго ўваходжанняў 12
        CorpusChart.LlmReport diphoneReport = GSON.fromJson(
                Files.readString(diphonesJson, StandardCharsets.UTF_8),
                CorpusChart.LlmReport.class
        );
        assertEquals("DIPHONE", diphoneReport.featureType());
        assertEquals(3, diphoneReport.totalSentences());
        assertEquals(4, diphoneReport.totalWords());
        assertEquals(CorpusChart.UNIQ_DIPHONES, diphoneReport.maxPossibleInLanguage());
        assertEquals(5, diphoneReport.finalSummary().uniqueCovered());
        assertEquals(12, diphoneReport.finalSummary().totalOccurrences());
        assertEquals(3, diphoneReport.finalSummary().reliability().once());
        assertEquals(1, diphoneReport.finalSummary().reliability().twoToFour());
        assertEquals(1, diphoneReport.finalSummary().reliability().fiveOrMore());
        assertEquals(2.4, diphoneReport.finalSummary().occurrencesPerFeature().mean(), 0.01);

        assertEquals(1, diphoneReport.curve().get(0).words());
        assertEquals(3, diphoneReport.curve().get(1).words());
        assertEquals(4, diphoneReport.curve().get(2).words());
        for (CorpusChart.CurvePoint pt : diphoneReport.curve()) {
            assertEquals(pt.uniqueTotal(), pt.once() + pt.twoToFour() + pt.fiveOrMore());
        }

        // Фанетычныя правілы не маюць UNIQ_* канстанты
        CorpusChart.LlmReport rulesReport = GSON.fromJson(
                Files.readString(rulesJson, StandardCharsets.UTF_8),
                CorpusChart.LlmReport.class
        );
        assertNull(rulesReport.maxPossibleInLanguage());
        assertNull(rulesReport.finalSummary().coveragePercent());
        assertEquals(2, rulesReport.finalSummary().uniqueCovered());

        // Праверка легенды і шкалы часу (100 слоў/хв, фармат HH:MM)
        List<XYChart> charts = CorpusChart.buildCharts(rows);
        assertEquals(3, charts.size());
        assertTrue(charts.get(0).getXAxisTitle().contains("100 слоў/хв"));
        assertTrue(charts.get(0).getXAxisTitle().contains("HH:MM"));
        assertEquals("00:00", CorpusChart.formatMinutesAsHHMM(0.0));
        assertEquals("00:05", CorpusChart.formatMinutesAsHHMM(5.4));
        assertEquals("01:30", charts.get(0).getStyler().getXAxisTickLabelsFormattingFunction().apply(90.0));
        assertEquals("02:15", CorpusChart.formatMinutesAsHHMM(135.0));
        double[] xData = charts.get(0).getSeriesCollection().iterator().next().getXData();
        assertEquals(3, xData.length);
        assertEquals(0.01, xData[0], 1e-6);
        assertEquals(0.03, xData[1], 1e-6);
        assertEquals(0.04, xData[2], 1e-6);
        assertTrue(charts.get(0).getSeriesCollection().stream()
                .anyMatch(s -> s.getName().contains(String.valueOf(CorpusChart.UNIQ_DIPHONES))));
        assertTrue(charts.get(1).getSeriesCollection().stream()
                .anyMatch(s -> s.getName().contains(String.valueOf(CorpusChart.UNIQ_TRIPHONES))));
    }

    @Test
    void savesIntoExistingDirectoryAndHandlesZeroRules(@TempDir Path tempDir) throws Exception {
        List<SentenceData> rows = List.of(
                new SentenceData("g1", "ма", "m a", null, null, "ma", null, null)
        );
        Path tsv = tempDir.resolve("corpus.tsv");
        SentenceData.writeTsv(tsv, rows);

        Path outDir = tempDir.resolve("out");
        Files.createDirectories(outDir);

        List<CorpusChart.SavedFiles> saved = CorpusChart.saveCharts(tsv, outDir);
        assertEquals(3, saved.size());
        assertNotNull(saved.get(2).pngFile());
        assertTrue(Files.exists(outDir.resolve("diphones.png")));
        assertTrue(Files.exists(outDir.resolve("diphones.json")));
        assertTrue(Files.exists(outDir.resolve("triphones.png")));
        assertTrue(Files.exists(outDir.resolve("triphones.json")));
        assertTrue(Files.exists(outDir.resolve("rules.png")));
        assertTrue(Files.exists(outDir.resolve("rules.json")));
    }
}
