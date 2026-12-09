package org.alex73.belvoice.ttscorpus.statistics;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import org.alex73.belvoice.ttscorpus.model.FeatureType;
import org.alex73.belvoice.ttscorpus.model.SentenceData;
import org.knowm.xchart.BitmapEncoder;
import org.knowm.xchart.SwingWrapper;
import org.knowm.xchart.XYChart;
import org.knowm.xchart.XYChartBuilder;
import org.knowm.xchart.XYSeries;
import org.knowm.xchart.style.Styler;
import org.knowm.xchart.style.markers.SeriesMarkers;

import java.awt.BasicStroke;
import java.awt.Color;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.stream.IntStream;

/**
 * Чытае корпус з TSV і будуе асобныя area-графікі росту фанетычных метрык
 * (дыфоны, трыфоны, фанетычныя правілы) у разрэзе надзейнасці паўтораў,
 * а таксама захоўвае побач JSON-файлы са звесткамі для аналізу ў LLM.
 */
public class CorpusChart {
    public static final int UNIQ_DIPHONES = 5100;
    public static final int UNIQ_TRIPHONES = 106000;
    public static final double WORDS_PER_MINUTE = 100.0;

    private static final int MAX_CURVE_POINTS = 100;
    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();

    private static final Color COLOR_ONCE = new Color(239, 154, 154);
    private static final Color COLOR_TWO_TO_FOUR = new Color(255, 213, 79);
    private static final Color COLOR_FIVE_PLUS = new Color(102, 187, 106);
    private static final Color COLOR_TOTAL_LINE = new Color(38, 50, 56);
    private static final Color COLOR_MEAN_OCCURRENCES = new Color(30, 136, 229);

    public record FeatureSeriesData(
            FeatureType featureType,
            String fileSuffix,
            String title,
            Integer maxPossibleInLanguage,
            double[] wordCounts,
            double[] stackTotal,
            double[] stackMid,
            double[] stackBottom,
            double[] meanOccurrences,
            double[] medianOccurrences,
            double[] p90Occurrences,
            int finalOnce,
            int finalTwoToFour,
            int finalFiveOrMore,
            long finalTotalOccurrences,
            double finalMeanOccurrences,
            double finalMedianOccurrences,
            int finalP90Occurrences,
            LlmReport report) {
    }

    public record ReliabilitySummary(
            int once,
            double oncePercent,
            int twoToFour,
            double twoToFourPercent,
            int fiveOrMore,
            double fiveOrMorePercent) {
    }

    public record OccurrencesSummary(
            int min,
            double median,
            double mean,
            int p90,
            int max) {
    }

    public record FinalSummary(
            int uniqueCovered,
            Double coveragePercent,
            Integer uncovered,
            long totalOccurrences,
            ReliabilitySummary reliability,
            OccurrencesSummary occurrencesPerFeature) {
    }

    public record CurvePoint(
            int sentence,
            long words,
            int uniqueTotal,
            Double coveragePercent,
            int once,
            int twoToFour,
            int fiveOrMore,
            long totalOccurrences,
            double meanOccurrences,
            double medianOccurrences,
            int p90Occurrences,
            int maxOccurrences) {
    }

    public record LlmReport(
            String featureType,
            String title,
            int totalSentences,
            long totalWords,
            Integer maxPossibleInLanguage,
            FinalSummary finalSummary,
            List<CurvePoint> curve) {
    }

    public record SavedFiles(Path pngFile, Path jsonFile) {
    }

    public static List<FeatureSeriesData> analyzeCorpus(Path tsvFile) {
        return analyzeCorpus(tsvFile, null);
    }

    public static List<FeatureSeriesData> analyzeCorpus(Path tsvFile, Double maxHours) {
        List<SentenceData> sentences = SentenceData.readTsv(tsvFile);
        if (maxHours != null) {
            if (maxHours <= 0) {
                throw new IllegalArgumentException("Колькасць гадзін павінна быць большай за 0: " + maxHours);
            }
            double maxWords = maxHours * 60.0 * WORDS_PER_MINUTE;
            List<SentenceData> limited = new ArrayList<>();
            long cumulativeWords = 0;
            for (SentenceData s : sentences) {
                if (s != null) {
                    cumulativeWords += countWords(s.text());
                }
                limited.add(s);
                if (cumulativeWords >= maxWords) {
                    break;
                }
            }
            sentences = limited;
        }
        return analyzeCorpus(sentences);
    }

    public static List<FeatureSeriesData> analyzeCorpus(List<SentenceData> sentences) {
        if (sentences == null || sentences.isEmpty()) {
            throw new IllegalArgumentException("Корпус пусты або не змяшчае сказаў");
        }

        int n = sentences.size();
        int[] wordsPerSentence = new int[n];
        IntStream.range(0, n).parallel().forEach(i -> {
            SentenceData s = sentences.get(i);
            if (s != null) {
                wordsPerSentence[i] = countWords(s.text());
            }
        });

        double[] wordCounts = new double[n];
        long cumulativeWords = 0;
        for (int i = 0; i < n; i++) {
            cumulativeWords += wordsPerSentence[i];
            wordCounts[i] = cumulativeWords;
        }
        final long totalWords = cumulativeWords;

        CompletableFuture<FeatureSeriesData> diphonesFuture = CompletableFuture.supplyAsync(() ->
                analyzeFeatureType(sentences, wordCounts, totalWords, FeatureType.DIPHONE, "diphones",
                        "Дыфоны (пары суседніх гукаў)", UNIQ_DIPHONES));
        CompletableFuture<FeatureSeriesData> triphonesFuture = CompletableFuture.supplyAsync(() ->
                analyzeFeatureType(sentences, wordCounts, totalWords, FeatureType.TRIPHONE, "triphones",
                        "Трыфоны (тройкі суседніх гукаў)", UNIQ_TRIPHONES));
        CompletableFuture<FeatureSeriesData> rulesFuture = CompletableFuture.supplyAsync(() ->
                analyzeFeatureType(sentences, wordCounts, totalWords, FeatureType.PHONETIC_RULE, "rules",
                        "Фанетычныя правілы", null));

        return List.of(diphonesFuture.join(), triphonesFuture.join(), rulesFuture.join());
    }

    private static FeatureSeriesData analyzeFeatureType(List<SentenceData> sentences,
                                                          double[] wordCounts,
                                                          long totalWords,
                                                          FeatureType type,
                                                          String fileSuffix,
                                                          String title,
                                                          Integer maxPossible) {
        int n = sentences.size();
        Set<Integer> checkpointIndices = selectCheckpoints(n);

        double[] stackTotal = new double[n];
        double[] stackMid = new double[n];
        double[] stackBottom = new double[n];
        double[] meanOccurrences = new double[n];
        double[] medianOccurrences = new double[n];
        double[] p90Occurrences = new double[n];

        Map<String, Integer> counts = new HashMap<>();
        FrequencyTracker freqTracker = new FrequencyTracker();
        int count1 = 0;
        int count2to4 = 0;
        int count5plus = 0;
        long totalOccurrences = 0;
        List<CurvePoint> curve = new ArrayList<>(checkpointIndices.size());

        for (int i = 0; i < n; i++) {
            SentenceData sentence = sentences.get(i);
            String semicolonValues = extractFeatureString(sentence, type);
            if (semicolonValues != null && !semicolonValues.isEmpty()) {
                int len = semicolonValues.length();
                int start = 0;
                for (int j = 0; j <= len; j++) {
                    if (j == len || semicolonValues.charAt(j) == ';') {
                        if (j > start) {
                            String feat = semicolonValues.substring(start, j);
                            int oldCnt = counts.getOrDefault(feat, 0);
                            int newCnt = oldCnt + 1;
                            counts.put(feat, newCnt);
                            freqTracker.update(oldCnt, newCnt);

                            if (oldCnt == 1) {
                                count1--;
                            } else if (oldCnt >= 2 && oldCnt <= 4) {
                                count2to4--;
                            } else if (oldCnt >= 5) {
                                count5plus--;
                            }

                            if (newCnt == 1) {
                                count1++;
                            } else if (newCnt <= 4) {
                                count2to4++;
                            } else {
                                count5plus++;
                            }
                            totalOccurrences++;
                        }
                        start = j + 1;
                    }
                }
            }

            int uniqueTotal = count1 + count2to4 + count5plus;
            stackBottom[i] = count5plus;
            stackMid[i] = count5plus + count2to4;
            stackTotal[i] = uniqueTotal;
            double mean = uniqueTotal > 0 ? (double) totalOccurrences / uniqueTotal : 0.0;
            OccurrencesSummary occ = freqTracker.summarize(uniqueTotal, totalOccurrences);
            meanOccurrences[i] = mean;
            medianOccurrences[i] = occ.median();
            p90Occurrences[i] = occ.p90();

            if (checkpointIndices.contains(i)) {
                Double covPct = maxPossible != null ? round2(100.0 * uniqueTotal / maxPossible) : null;
                curve.add(new CurvePoint(
                        i + 1,
                        (long) wordCounts[i],
                        uniqueTotal,
                        covPct,
                        count1,
                        count2to4,
                        count5plus,
                        totalOccurrences,
                        round2(mean),
                        round2(occ.median()),
                        occ.p90(),
                        occ.max()
                ));
            }
        }

        int finalUnique = count1 + count2to4 + count5plus;
        double finalMean = finalUnique > 0 ? (double) totalOccurrences / finalUnique : 0.0;
        OccurrencesSummary finalOcc = freqTracker.summarize(finalUnique, totalOccurrences);
        double finalMedian = finalOcc.median();
        int finalP90 = finalOcc.p90();
        Double finalCovPct = maxPossible != null ? round2(100.0 * finalUnique / maxPossible) : null;
        Integer uncovered = maxPossible != null ? Math.max(0, maxPossible - finalUnique) : null;

        ReliabilitySummary reliability = new ReliabilitySummary(
                count1,
                finalUnique > 0 ? round2(100.0 * count1 / finalUnique) : 0.0,
                count2to4,
                finalUnique > 0 ? round2(100.0 * count2to4 / finalUnique) : 0.0,
                count5plus,
                finalUnique > 0 ? round2(100.0 * count5plus / finalUnique) : 0.0
        );

        FinalSummary finalSummary = new FinalSummary(
                finalUnique,
                finalCovPct,
                uncovered,
                totalOccurrences,
                reliability,
                finalOcc
        );

        LlmReport report = new LlmReport(
                type.name(),
                title,
                n,
                totalWords,
                maxPossible,
                finalSummary,
                curve
        );

        return new FeatureSeriesData(
                type,
                fileSuffix,
                title,
                maxPossible,
                wordCounts,
                stackTotal,
                stackMid,
                stackBottom,
                meanOccurrences,
                medianOccurrences,
                p90Occurrences,
                count1,
                count2to4,
                count5plus,
                totalOccurrences,
                finalMean,
                finalMedian,
                finalP90,
                report
        );
    }

    public static XYChart buildChart(FeatureSeriesData data) {
        double[] xMinutes = new double[data.wordCounts().length];
        for (int i = 0; i < data.wordCounts().length; i++) {
            xMinutes[i] = data.wordCounts()[i] / WORDS_PER_MINUTE;
        }

        XYChart chart = new XYChartBuilder()
                .width(1920)
                .height(1080)
                .title(data.title() + " — рост пакрыцця і надзейнасці")
                .xAxisTitle("Час чытання, HH:MM (100 слоў/хв)")
                .yAxisTitle("Колькасць унікальных прыкмет")
                .build();

        chart.getStyler().setLegendVisible(true);
        chart.getStyler().setLegendPosition(Styler.LegendPosition.InsideNW);
        chart.getStyler().setYAxisGroupPosition(1, Styler.YAxisPosition.Right);
        chart.setYAxisGroupTitle(1, "Колькасць паўтораў");
        chart.getStyler().setXAxisTickLabelsFormattingFunction(CorpusChart::formatMinutesAsHHMM);
        chart.getStyler().setCustomCursorXDataFormattingFunction(CorpusChart::formatMinutesAsHHMM);

        XYSeries sOnce = chart.addSeries(
                String.format(Locale.US, "1 раз: %d", data.finalOnce()),
                xMinutes,
                data.stackTotal()
        );
        sOnce.setXYSeriesRenderStyle(XYSeries.XYSeriesRenderStyle.Area);
        sOnce.setMarker(SeriesMarkers.NONE);
        sOnce.setFillColor(COLOR_ONCE);
        sOnce.setLineColor(COLOR_ONCE);

        XYSeries sTwoToFour = chart.addSeries(
                String.format(Locale.US, "2..4 разы: %d", data.finalTwoToFour()),
                xMinutes,
                data.stackMid()
        );
        sTwoToFour.setXYSeriesRenderStyle(XYSeries.XYSeriesRenderStyle.Area);
        sTwoToFour.setMarker(SeriesMarkers.NONE);
        sTwoToFour.setFillColor(COLOR_TWO_TO_FOUR);
        sTwoToFour.setLineColor(COLOR_TWO_TO_FOUR);

        XYSeries sFivePlus = chart.addSeries(
                String.format(Locale.US, "5 і больш разоў: %d", data.finalFiveOrMore()),
                xMinutes,
                data.stackBottom()
        );
        sFivePlus.setXYSeriesRenderStyle(XYSeries.XYSeriesRenderStyle.Area);
        sFivePlus.setMarker(SeriesMarkers.NONE);
        sFivePlus.setFillColor(COLOR_FIVE_PLUS);
        sFivePlus.setLineColor(COLOR_FIVE_PLUS);

        int finalTotal = data.finalOnce() + data.finalTwoToFour() + data.finalFiveOrMore();
        String totalLabel = data.maxPossibleInLanguage() != null
                ? String.format(Locale.US, "Усяго пакрыта: %d з %d (%.1f%%)",
                        finalTotal, data.maxPossibleInLanguage(),
                        100.0 * finalTotal / data.maxPossibleInLanguage())
                : String.format(Locale.US, "Усяго пакрыта: %d", finalTotal);
        XYSeries sTotal = chart.addSeries(totalLabel, xMinutes, data.stackTotal());
        sTotal.setXYSeriesRenderStyle(XYSeries.XYSeriesRenderStyle.Line);
        sTotal.setMarker(SeriesMarkers.NONE);
        sTotal.setLineColor(COLOR_TOTAL_LINE);
        sTotal.setLineStyle(new BasicStroke(2.0f));

        XYSeries sMean = chart.addSeries(
                String.format(Locale.US, "Сярэдняя колькасць паўтораў (правая вось): %.2f",
                        data.finalMeanOccurrences()),
                xMinutes,
                data.meanOccurrences()
        );
        sMean.setXYSeriesRenderStyle(XYSeries.XYSeriesRenderStyle.Line);
        sMean.setMarker(SeriesMarkers.NONE);
        sMean.setYAxisGroup(1);
        sMean.setLineColor(COLOR_MEAN_OCCURRENCES);
        sMean.setLineStyle(new BasicStroke(2.0f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_MITER,
                10.0f, new float[]{6.0f, 4.0f}, 0.0f));

        XYSeries sMedian = chart.addSeries(
                String.format(Locale.US, "Медыянная колькасць паўтораў (правая вось): %.2f",
                        data.finalMedianOccurrences()),
                xMinutes,
                data.medianOccurrences()
        );
        sMedian.setXYSeriesRenderStyle(XYSeries.XYSeriesRenderStyle.Line);
        sMedian.setMarker(SeriesMarkers.NONE);
        sMedian.setYAxisGroup(1);
        sMedian.setLineColor(new Color(0x00, 0x89, 0x7B));
        sMedian.setLineStyle(new BasicStroke(2.0f));

        XYSeries sP90 = chart.addSeries(
                String.format(Locale.US, "90-перцэнтыль паўтораў (правая вось): %d",
                        data.finalP90Occurrences()),
                xMinutes,
                data.p90Occurrences()
        );
        sP90.setXYSeriesRenderStyle(XYSeries.XYSeriesRenderStyle.Line);
        sP90.setMarker(SeriesMarkers.NONE);
        sP90.setYAxisGroup(1);
        sP90.setLineColor(new Color(0x6A, 0x1B, 0x9A));
        sP90.setLineStyle(new BasicStroke(1.8f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_MITER,
                10.0f, new float[]{2.0f, 3.0f}, 0.0f));

        return chart;
    }

    public static List<XYChart> buildCharts(Path tsvFile) {
        return buildCharts(tsvFile, null);
    }

    public static List<XYChart> buildCharts(Path tsvFile, Double maxHours) {
        return analyzeCorpus(tsvFile, maxHours).stream().map(CorpusChart::buildChart).toList();
    }

    public static List<XYChart> buildCharts(List<SentenceData> sentences) {
        return analyzeCorpus(sentences).stream().map(CorpusChart::buildChart).toList();
    }

    public static List<SavedFiles> saveCharts(Path tsvFile, Path outputDir) throws IOException {
        return saveCharts(tsvFile, outputDir, null);
    }

    public static List<SavedFiles> saveCharts(Path tsvFile, Path outputDir, Double maxHours) throws IOException {
        List<FeatureSeriesData> datasets = analyzeCorpus(tsvFile, maxHours);
        Files.createDirectories(outputDir);

        return datasets.parallelStream().map(data -> {
            Path pngFile = resolveOutputFile(outputDir, data.fileSuffix(), ".png");
            Path jsonFile = resolveOutputFile(outputDir, data.fileSuffix(), ".json");
            try {
                XYChart chart = buildChart(data);
                BitmapEncoder.saveBitmap(chart, pngFile.toString(), BitmapEncoder.BitmapFormat.PNG);
                Files.writeString(jsonFile, GSON.toJson(data.report()), StandardCharsets.UTF_8);
                return new SavedFiles(pngFile, jsonFile);
            } catch (IOException e) {
                throw new java.io.UncheckedIOException(e);
            }
        }).toList();
    }

    private static Path resolveOutputFile(Path outputPath, String suffix, String ext) {
            return outputPath.resolve(suffix + ext);
    }

    public static void showCharts(Path tsvFile) {
        showCharts(tsvFile, null);
    }

    public static void showCharts(Path tsvFile, Double maxHours) {
        List<XYChart> charts = buildCharts(tsvFile, maxHours);
        new SwingWrapper<>(charts).displayChartMatrix();
    }

    private static Set<Integer> selectCheckpoints(int n) {
        Set<Integer> indices = new LinkedHashSet<>();
        for (int i = 0; i < Math.min(5, n); i++) {
            indices.add(i);
        }
        if (n > 1) {
            int steps = Math.min(MAX_CURVE_POINTS, n - 1);
            for (int s = 1; s <= steps; s++) {
                int idx = (int) Math.round((double) s * (n - 1) / steps);
                indices.add(idx);
            }
        }
        indices.add(n - 1);
        return indices;
    }

    private static String extractFeatureString(SentenceData sentence, FeatureType type) {
        if (sentence == null) {
            return null;
        }
        return switch (type) {
            case DIGRAPH -> sentence.digraph();
            case TRIGRAPH -> sentence.trigraph();
            case DIPHONE -> sentence.diphone();
            case TRIPHONE -> sentence.triphone();
            case PHONETIC_RULE -> sentence.phoneticRule();
            default -> null;
        };
    }

    private static final class FrequencyTracker {
        private int[] freqCount = new int[256];
        private int minFreq = 0;
        private int maxFreq = 0;

        void update(int oldCnt, int newCnt) {
            if (newCnt >= freqCount.length) {
                freqCount = Arrays.copyOf(freqCount, Math.max(freqCount.length * 2, newCnt + 1));
            }
            if (oldCnt > 0) {
                freqCount[oldCnt]--;
            }
            freqCount[newCnt]++;
            if (newCnt > maxFreq) {
                maxFreq = newCnt;
            }
            if (oldCnt == 0) {
                minFreq = 1;
            } else if (oldCnt == minFreq && freqCount[oldCnt] == 0) {
                while (minFreq <= maxFreq && freqCount[minFreq] == 0) {
                    minFreq++;
                }
            }
        }

        OccurrencesSummary summarize(int uniqueTotal, long totalOccurrences) {
            if (uniqueTotal == 0) {
                return new OccurrencesSummary(0, 0.0, 0.0, 0, 0);
            }
            int k1 = (uniqueTotal - 1) / 2;
            int k2 = uniqueTotal / 2;
            int p90Idx = Math.max(0, Math.min((int) Math.ceil(0.9 * uniqueTotal) - 1, uniqueTotal - 1));

            int med1 = -1;
            int med2 = -1;
            int p90 = -1;
            int cum = 0;
            for (int f = minFreq; f <= maxFreq; f++) {
                int c = freqCount[f];
                if (c == 0) {
                    continue;
                }
                cum += c;
                if (med1 == -1 && cum > k1) {
                    med1 = f;
                }
                if (med2 == -1 && cum > k2) {
                    med2 = f;
                }
                if (p90 == -1 && cum > p90Idx) {
                    p90 = f;
                    break;
                }
            }
            double mean = (double) totalOccurrences / uniqueTotal;
            double median = (med1 + med2) / 2.0;
            return new OccurrencesSummary(minFreq, round2(median), round2(mean), p90, maxFreq);
        }
    }

    static int countWords(String line) {
        if (line == null || line.isBlank()) {
            return 0;
        }
        int words = 0;
        boolean inWord = false;
        int len = line.length();
        for (int i = 0; i < len; i++) {
            char c = line.charAt(i);
            boolean isWordChar = c == '-' || c == '\u0301' || c == '\u02bc' || (c >= '\u0400' && c <= '\u04FF');
            if (isWordChar) {
                if (!inWord) {
                    words++;
                    inWord = true;
                }
            } else {
                inWord = false;
            }
        }
        return words;
    }

    static String formatMinutesAsHHMM(double minutes) {
        long totalMinutes = Math.max(0L, Math.round(minutes));
        long hours = totalMinutes / 60;
        long mins = totalMinutes % 60;
        return String.format(Locale.ROOT, "%02d:%02d", hours, mins);
    }

    private static double round2(double value) {
        return Math.round(value * 100.0) / 100.0;
    }

    public static void main(String[] args) throws IOException {
        if (args.length < 1 || args.length > 3) {
            System.err.println("Usage: CorpusChart <corpus.tsv> [output_dir] [hours]");
            System.exit(1);
        }
        Path tsvFile = Path.of(args[0]);
        Path outputDir = null;
        Double maxHours = null;
        if (args.length == 2) {
            try {
                maxHours = Double.parseDouble(args[1]);
            } catch (NumberFormatException e) {
                outputDir = Path.of(args[1]);
            }
        } else if (args.length == 3) {
            outputDir = Path.of(args[1]);
            maxHours = Double.parseDouble(args[2]);
        }

        if (outputDir != null) {
            List<SavedFiles> saved = saveCharts(tsvFile, outputDir, maxHours);
            for (SavedFiles files : saved) {
                System.out.println("Графік захаваны ў " + files.pngFile() + " (даныя: " + files.jsonFile() + ")");
            }
        } else {
            showCharts(tsvFile, maxHours);
        }
    }
}
