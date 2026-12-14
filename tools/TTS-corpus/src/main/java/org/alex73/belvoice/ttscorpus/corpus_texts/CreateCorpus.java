package org.alex73.belvoice.ttscorpus.corpus_texts;

import org.alex73.belvoice.ttscorpus.g2p.FeatureExtractor;
import org.alex73.belvoice.ttscorpus.model.Feature;
import org.alex73.belvoice.ttscorpus.model.FeatureType;
import org.alex73.belvoice.ttscorpus.model.SentenceData;
import org.alex73.belvoice.ttscorpus.statistics.CorpusChart;
import org.alex73.belvoice.ttscorpus.statistics.CorpusStatistics;

import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.*;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import java.util.stream.Stream;

/**
 * Модуль 1: стварэнне корпуса TTS з тэкставых файлаў па прагным алгарытме (Greedy Algorithm).
 * <p>
 * Як працуе праграма:
 * 1. Калі выніковы файл корпуса ўжо існуе, чытае з яго ўжо адабраныя радкі і падлічвае іх фанетычныя прыкметы.
 * 2. Рэкурсіўна чытае ўсе .tsv файлы каталога {@code inputDir}.
 * 3. Прагны алгарытм ({@link #selectCorpusWithStats}) на кожным кроку выбірае радкі з найбольшай узважанай карыснасцю
 * (з улікам квадратычнага змяншэння вагі ўжо пакрытых дыфонаў і трыфонаў) і атамарна запісвае іх у {@code outputFile},
 * пакуль у {@code outputFile} не будзе дасягнута {@code maxWords} слоў.
 */
public class CreateCorpus {

    public static final Map<FeatureType, Double> DEFAULT_FEATURE_WEIGHTS = Map.of(
            FeatureType.DIPHONE, 100.0,
            FeatureType.TRIPHONE, 10.0
    );

    private final Map<FeatureType, Double> featureWeights;
    private final Map<Feature, Integer> corpusFeatureCounts = new HashMap<>();

    public record Candidate(SentenceData data, int wordsCount, Set<Feature> features,
                            Map<Feature, Integer> featureCounts, int diphoneCount) {
        public Candidate(SentenceData data, int wordsCount, Set<Feature> features) {
            this(data, wordsCount, features, defaultFeatureCounts(features));
        }

        public Candidate(SentenceData data, int wordsCount, Set<Feature> features,
                         Map<Feature, Integer> featureCounts) {
            this(data, wordsCount, features, featureCounts, calculateDiphoneCount(featureCounts));
        }

        private static Map<Feature, Integer> defaultFeatureCounts(Set<Feature> features) {
            Map<Feature, Integer> counts = new HashMap<>(features.size());
            for (Feature f : features) {
                counts.put(f, 1);
            }
            return Collections.unmodifiableMap(counts);
        }

        private static int calculateDiphoneCount(Map<Feature, Integer> featureCounts) {
            int count = 0;
            for (Map.Entry<Feature, Integer> entry : featureCounts.entrySet()) {
                if (entry.getKey().type() == FeatureType.DIPHONE) {
                    count += entry.getValue();
                }
            }
            return count;
        }
    }

    protected record SelectionResult(List<Candidate> selected, double firstScore, double lastScore) {
    }

    private static final class ScoredCandidate {
        final Candidate candidate;
        final int orderIndex;
        int listIndex;
        double score;

        ScoredCandidate(Candidate candidate, int orderIndex, int listIndex, double score) {
            this.candidate = candidate;
            this.orderIndex = orderIndex;
            this.listIndex = listIndex;
            this.score = score;
        }
    }

    private final Path outputFile;
    private final List<SentenceData> existingLines = new ArrayList<>();
    private final List<Candidate> initialCandidates = new ArrayList<>();
    private boolean outputFileHasHeader = false;

    public CreateCorpus() {
        this(null);
    }

    public CreateCorpus(Path outputFile) {
        Map<FeatureType, Double> weights = new EnumMap<>(FeatureType.class);
        for (FeatureType type : FeatureType.values()) {
            weights.put(type, DEFAULT_FEATURE_WEIGHTS.getOrDefault(type, 0.0));
        }
        this.featureWeights = Collections.unmodifiableMap(weights);
        this.outputFile = outputFile;

        if (outputFile == null) {
            return;
        }

        if (Files.exists(outputFile)) {
            List<SentenceData> read = SentenceData.readTsv(outputFile);
            outputFileHasHeader = true;
            for (SentenceData wd : read) {
                if (wd != null) {
                    existingLines.add(wd);
                }
            }
        }
        System.out.println("Існуючых радкоў у корпусе: " + existingLines.size());

        initialCandidates.addAll(existingLines.parallelStream()
                .map(this::createCandidate)
                .toList());

        corpusFeatureCounts.clear();
        for (Candidate c : initialCandidates) {
            for (Map.Entry<Feature, Integer> entry : c.featureCounts().entrySet()) {
                corpusFeatureCounts.merge(entry.getKey(), entry.getValue(), Integer::sum);
            }
        }
        String fileName = outputFile != null ? outputFile.getFileName().toString() : "";
        CorpusStatistics.printCorpusStats("пачатак, з " + fileName, initialCandidates, corpusFeatureCounts, Map.of());
    }

    /**
     * Падлічвае колькасць слоў у тэксце.
     */
    public int extractWordsCount(String line) {
        if (line == null || line.isBlank()) {
            return 0;
        }
        // Выдаляем нелітарныя знакі (акрамя націску \u0301, злучка і апострафа), разбіваем па прабелах
        String[] words = line.split("[^\\-\u0301\u02bc\u0400-\u04FF]+");
        if (words.length == 0) {
            throw new RuntimeException("Немагчыма падлічыць колькасць слоў у радку: " + line);
        }
        return words[0].isEmpty() ? words.length - 1 : words.length;
    }

    /**
     * Стварае аб'ект Candidate для радка.
     */
    public Candidate createCandidate(SentenceData line) {
        Map<Feature, Integer> counts = FeatureExtractor.extractFeatureCounts(line);
        return new Candidate(line, extractWordsCount(line.text()), counts.keySet(), Collections.unmodifiableMap(counts));
    }

    /**
     * Вылічвае карыснасць (score) кандыдата з улікам квадратычнага змяншэння вагі:
     * baseWeight / ((1 + count) * (1 + count)), памножаную на колькасць паўтораў прыкметы ў сказе
     * і нармалізаваную на агульную колькасць слоў у сказе.
     */
    protected double calculateScore(Candidate candidate, Map<Feature, Integer> corpusFeatureCounts) {
        int diphoneCount = candidate.wordsCount(); //diphoneCount();
        if (diphoneCount <= 0) {
            return 0.0;
        }
        double totalWeight = 0.0;
        for (Map.Entry<Feature, Integer> entry : candidate.featureCounts().entrySet()) {
            Feature feature = entry.getKey();
            int occurrences = entry.getValue();
            double baseWeight = featureWeights.getOrDefault(feature.type(), 0.0);
            if (baseWeight > 0.0) {
                int count = corpusFeatureCounts.getOrDefault(feature, 0);
                long denom = (long) (1 + count) * (1 + count);
                totalWeight += occurrences * (baseWeight / denom);
            }
        }
        return totalWeight / diphoneCount;
    }

    /**
     * Выконвае прагны адбор да {@code maxLinesToSelect} сказаў з {@code rawCandidateLines}
     * (без дубляў). Выбраныя радкі выдаляюцца з {@code rawCandidateLines},
     * а бягучая статыстыка прыкмет абнаўляецца ў {@link #corpusFeatureCounts}.
     *
     * @param rawCandidateLines змяняльны спіс унікальных кандыдатаў
     * @param maxLinesToSelect  максімальная колькасць радкоў для адбору за крок (<= 0 без ліміту)
     * @return вынік адбору з выбранымі радкамі і пачатковым/канчатковым score
     */
    protected SelectionResult selectCorpusWithStats(List<Candidate> rawCandidateLines, int maxLinesToSelect) {
        if (rawCandidateLines.isEmpty()) {
            return new SelectionResult(List.of(), 0.0, 0.0);
        }
        List<ScoredCandidate> byListIndex = new ArrayList<>(rawCandidateLines.size());
        PriorityQueue<ScoredCandidate> pq = buildCandidateQueue(rawCandidateLines, byListIndex);
        return selectFromQueue(pq, rawCandidateLines, byListIndex, maxLinesToSelect, 0);
    }

    private PriorityQueue<ScoredCandidate> buildCandidateQueue(List<Candidate> candidates,
                                                               List<ScoredCandidate> byListIndex) {
        int n = candidates.size();
        ScoredCandidate[] initial = IntStream.range(0, n)
                .parallel()
                .mapToObj(i -> {
                    Candidate c = candidates.get(i);
                    double score = calculateScore(c, corpusFeatureCounts);
                    return new ScoredCandidate(c, i, i, score);
                })
                .toArray(ScoredCandidate[]::new);

        if (byListIndex != null) {
            byListIndex.clear();
            Collections.addAll(byListIndex, initial);
        }

        List<ScoredCandidate> positive = new ArrayList<>(n);
        for (ScoredCandidate sc : initial) {
            if (sc.score > 0.0) {
                positive.add(sc);
            }
        }

        PriorityQueue<ScoredCandidate> pq = new PriorityQueue<>(
                Math.max(1, positive.size()),
                (a, b) -> {
                    int cmp = Double.compare(b.score, a.score);
                    return (cmp != 0) ? cmp : Integer.compare(a.orderIndex, b.orderIndex);
                }
        );
        pq.addAll(positive);
        return pq;
    }

    private SelectionResult selectFromQueue(PriorityQueue<ScoredCandidate> pq,
                                            List<Candidate> rawCandidateLines,
                                            List<ScoredCandidate> byListIndex,
                                            int maxLinesToSelect,
                                            int maxWordsToSelect) {
        List<Candidate> selected = new ArrayList<>();
        int targetCount = (maxLinesToSelect > 0) ? maxLinesToSelect : pq.size();
        int selectedWords = 0;
        double firstScore = 0.0;
        double lastScore = 0.0;

        while (!pq.isEmpty()
                && selected.size() < targetCount
                && (maxWordsToSelect <= 0 || selectedWords < maxWordsToSelect)) {
            ScoredCandidate top = pq.poll();
            double currentScore = calculateScore(top.candidate, corpusFeatureCounts);
            if (currentScore <= 0.0) {
                continue;
            }

            // Lazy Greedy: паколькі score можа толькі змяншацца, дастаткова параўнаць з вяршыняй чаргі
            ScoredCandidate next = pq.peek();
            if (next != null && (currentScore < next.score
                    || (currentScore == next.score && top.orderIndex > next.orderIndex))) {
                top.score = currentScore;
                pq.add(top);
                continue;
            }

            if (selected.isEmpty()) {
                firstScore = currentScore;
            }
            lastScore = currentScore;

            selected.add(top.candidate);
            selectedWords += top.candidate.wordsCount();
            if (rawCandidateLines != null && byListIndex != null) {
                int removeIdx = top.listIndex;
                int lastIdx = rawCandidateLines.size() - 1;
                if (removeIdx != lastIdx) {
                    Candidate lastCand = rawCandidateLines.get(lastIdx);
                    ScoredCandidate lastScored = byListIndex.get(lastIdx);
                    rawCandidateLines.set(removeIdx, lastCand);
                    byListIndex.set(removeIdx, lastScored);
                    lastScored.listIndex = removeIdx;
                }
                rawCandidateLines.remove(lastIdx);
                byListIndex.remove(lastIdx);
            }

            for (Map.Entry<Feature, Integer> entry : top.candidate.featureCounts().entrySet()) {
                corpusFeatureCounts.merge(entry.getKey(), entry.getValue(), Integer::sum);
            }
        }

        return new SelectionResult(selected, firstScore, lastScore);
    }

    /**
     * Стварае або дапаўняе корпус з каталога тэкстаў у TSV-файл.
     */
    public void generateCorpus(Path inputDir, int maxWords) throws Exception {
        int existingWords = initialCandidates.stream().mapToInt(Candidate::wordsCount).sum();
        if (maxWords > 0 && existingWords >= maxWords) {
            System.out.println("Корпус ужо змяшчае дастатковую колькасць слоў: " + existingWords + " >= " + maxWords);
            return;
        }

        Set<String> seenTexts = existingLines.stream()
                .map(SentenceData::text)
                .collect(Collectors.toCollection(HashSet::new));

        List<Path> tsvFiles;
        try (Stream<Path> walk = Files.walk(inputDir)) {
            tsvFiles = walk
                    .filter(Files::isRegularFile)
                    .filter(p -> p.getFileName().toString().toLowerCase().endsWith(".tsv"))
                    .sorted()
                    .toList();
        }
        List<Candidate> newCandidates = tsvFiles.stream()
                .map(SentenceData::readTsv).flatMap(List::stream)
                .parallel()
                .filter(s -> !seenTexts.contains(s.text()))
                .map(this::createCandidate)
                .collect(Collectors.toList());

        System.out.println("Прачытана новых унікальных радкоў-кандыдатаў з каталога: " + newCandidates.size());

        Map<FeatureType, Set<Feature>> availableFeatures =
                CorpusStatistics.collectAvailableFeatures(initialCandidates, newCandidates);

        if (outputFile.getParent() != null) {
            Files.createDirectories(outputFile.getParent());
        }

        PriorityQueue<ScoredCandidate> candidateQueue = buildCandidateQueue(newCandidates, null);
        int wordsToSelect = (maxWords > 0) ? (maxWords - existingWords) : 0;
        SelectionResult result = selectFromQueue(candidateQueue, null, null, 0, wordsToSelect);
        List<Candidate> allSelected = result.selected();
        double firstScore = result.firstScore();
        double lastScore = result.lastScore();

        if (!allSelected.isEmpty() || !outputFileHasHeader) {
            Path targetDir = (outputFile.getParent() != null) ? outputFile.getParent() : Path.of(".");
            Path tempFile = Files.createTempFile(targetDir, outputFile.getFileName().toString() + ".", ".tmp");
            try {
                try (BufferedWriter writer = Files.newBufferedWriter(tempFile, StandardCharsets.UTF_8)) {
                    writer.write(SentenceData.TSV_HEADER);
                    writer.newLine();
                    for (SentenceData existing : existingLines) {
                        SentenceData.writeRow(writer, existing);
                    }
                    for (Candidate c : allSelected) {
                        SentenceData.writeRow(writer, c.data());
                    }
                }
                try {
                    Files.move(tempFile, outputFile, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
                } catch (AtomicMoveNotSupportedException e) {
                    Files.move(tempFile, outputFile, StandardCopyOption.REPLACE_EXISTING);
                }
                outputFileHasHeader = true;
            } finally {
                Files.deleteIfExists(tempFile);
            }
        }
        System.out.println("Адабрана і запісана новых радкоў у " + outputFile + ": " + allSelected.size());

        List<Candidate> finalCandidates = new ArrayList<>(initialCandidates.size() + allSelected.size());
        finalCandidates.addAll(initialCandidates);
        finalCandidates.addAll(allSelected);

        CorpusStatistics.printCorpusStats("канец працы", finalCandidates, corpusFeatureCounts, availableFeatures);
        if (!allSelected.isEmpty()) {
            System.out.printf(Locale.US,
                    "Карыснасць дададзеных сказаў (чым вышэй, тым больш новых і рэдкіх гукаў на 1 дыфон): першы сказ = %.4f, апошні = %.4f%n",
                    firstScore, lastScore);
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2 || args.length > 3) {
            System.err.println("Usage: CreateCorpus <input-texts-dir> <output-corpus-file> [hours]");
            System.exit(1);
        }

        Path inputDir = Path.of(args[0]);
        Path outputFile = Path.of(args[1]);
        int hours = (args.length == 3) ? Integer.parseInt(args[2]) : 0;

        new CreateCorpus(outputFile).generateCorpus(inputDir, (int) CorpusChart.WORDS_PER_MINUTE * 60 * hours);
    }
}
