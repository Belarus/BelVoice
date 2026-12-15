package org.alex73.belvoice.ttscorpus.corpus_texts;

import org.alex73.belvoice.ttscorpus.g2p.FeatureExtractor;
import org.alex73.belvoice.ttscorpus.model.CorpusScoring;
import org.alex73.belvoice.ttscorpus.model.Feature;
import org.alex73.belvoice.ttscorpus.model.FeatureRegistry;
import org.alex73.belvoice.ttscorpus.model.FeatureType;
import org.alex73.belvoice.ttscorpus.model.SentenceData;
import org.alex73.belvoice.ttscorpus.statistics.CorpusChart;
import org.alex73.belvoice.ttscorpus.statistics.CorpusStatistics;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.io.UncheckedIOException;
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
public class CreateCorpusFromTexts {

    public static final Map<FeatureType, Double> DEFAULT_FEATURE_WEIGHTS = CorpusScoring.DEFAULT_FEATURE_WEIGHTS;

    private final Map<FeatureType, Double> featureWeights;
    private final double[] weightsByType;
    private final FeatureRegistry featureRegistry = new FeatureRegistry();
    private int[] corpusFeatureCounts = new int[0];

    public record Candidate(int fileId, long byteOffset, int wordsCount, int[] featureIds, int diphoneCount) {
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

    public CreateCorpusFromTexts() {
        this(null);
    }

    public CreateCorpusFromTexts(Path outputFile) {
        this.featureWeights = CorpusScoring.normalizeWeights(DEFAULT_FEATURE_WEIGHTS);
        this.weightsByType = CorpusScoring.toWeightArray(this.featureWeights);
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

        corpusFeatureCounts = new int[featureRegistry.size()];
        for (SentenceData line : existingLines) {
            addSentenceFeaturesToCorpus(line);
        }
        String fileName = outputFile != null ? outputFile.getFileName().toString() : "";
        int[] initialWordLengths = initialCandidates.stream().mapToInt(Candidate::wordsCount).toArray();
        CorpusStatistics.printCorpusStats("пачатак, з " + fileName, existingLines, initialWordLengths, buildCorpusFeatureCountsMap());
    }

    public FeatureRegistry getFeatureRegistry() {
        return featureRegistry;
    }

    private void addCorpusFeatureCount(int featureId, int delta) {
        if (featureId >= corpusFeatureCounts.length) {
            int newSize = Math.max(featureId + 1, Math.max(16, corpusFeatureCounts.length * 2));
            corpusFeatureCounts = Arrays.copyOf(corpusFeatureCounts, newSize);
        }
        corpusFeatureCounts[featureId] += delta;
    }

    private void addSentenceFeaturesToCorpus(SentenceData line) {
        for (Map.Entry<Feature, Integer> entry : FeatureExtractor.extractFeatureCounts(line).entrySet()) {
            int id = featureRegistry.getOrCreateId(entry.getKey());
            addCorpusFeatureCount(id, entry.getValue());
        }
    }

    private Map<Feature, Integer> buildCorpusFeatureCountsMap() {
        Map<Feature, Integer> map = new HashMap<>();
        for (int id = 0; id < corpusFeatureCounts.length; id++) {
            int count = corpusFeatureCounts[id];
            if (count > 0) {
                map.put(featureRegistry.getFeature(id), count);
            }
        }
        return map;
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
     * Стварае аб'ект Candidate для радка (у памяці, без прывязкі да файла).
     */
    public Candidate createCandidate(SentenceData line) {
        return createCandidate(line, -1, -1L);
    }

    /**
     * Стварае аб'ект Candidate для радка з прывязкай да файла і байтавага зруху.
     */
    public Candidate createCandidate(SentenceData line, int fileId, long byteOffset) {
        Map<Feature, Integer> counts = FeatureExtractor.extractFeatureCounts(line);
        int diphoneCount = 0;
        int[] featureIds = new int[counts.size()];
        int idx = 0;
        for (Map.Entry<Feature, Integer> entry : counts.entrySet()) {
            Feature feature = entry.getKey();
            featureIds[idx++] = featureRegistry.getOrCreateId(feature);
            if (feature.type() == FeatureType.DIPHONE) {
                diphoneCount += entry.getValue();
            }
        }
        return new Candidate(fileId, byteOffset, extractWordsCount(line.text()), featureIds, diphoneCount);
    }

    /**
     * Стварае аб'ект Candidate для тэстаў з набору прыкмет.
     */
    public Candidate createCandidate(int wordsCount, Set<Feature> features) {
        int[] featureIds = new int[features.size()];
        int diphoneCount = 0;
        int idx = 0;
        for (Feature f : features) {
            featureIds[idx++] = featureRegistry.getOrCreateId(f);
            if (f.type() == FeatureType.DIPHONE) {
                diphoneCount++;
            }
        }
        return new Candidate(-1, -1L, wordsCount, featureIds, diphoneCount);
    }

    /**
     * Вылічвае карыснасць (score) кандыдата з улікам квадратычнага змяншэння вагі
     * і нармалізацыяй на агульную колькасць слоў у сказе.
     */
    protected double calculateScore(Candidate candidate, Map<Feature, Integer> counts) {
        return CorpusScoring.calculateScore(
                candidate.featureIds(),
                candidate.wordsCount(),
                counts,
                featureRegistry,
                featureWeights
        );
    }

    private double calculateScore(Candidate candidate) {
        return CorpusScoring.calculateScore(
                candidate.featureIds(),
                candidate.wordsCount(),
                corpusFeatureCounts,
                featureRegistry,
                weightsByType
        );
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
        return selectFromQueue(pq, rawCandidateLines, byListIndex, maxLinesToSelect, 0, null, null);
    }

    private PriorityQueue<ScoredCandidate> buildCandidateQueue(List<Candidate> candidates,
                                                               List<ScoredCandidate> byListIndex) {
        int n = candidates.size();
        ScoredCandidate[] initial = IntStream.range(0, n)
                .parallel()
                .mapToObj(i -> {
                    Candidate c = candidates.get(i);
                    double score = calculateScore(c);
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
                                            int maxWordsToSelect,
                                            RandomAccessFile[] rafs,
                                            SentenceData.TsvColumns[] fileColumns) {
        List<Candidate> selected = new ArrayList<>();
        int targetCount = (maxLinesToSelect > 0) ? maxLinesToSelect : pq.size();
        int selectedWords = 0;
        double firstScore = 0.0;
        double lastScore = 0.0;

        while (!pq.isEmpty()
                && selected.size() < targetCount
                && (maxWordsToSelect <= 0 || selectedWords < maxWordsToSelect)) {
            ScoredCandidate top = pq.poll();
            double currentScore = calculateScore(top.candidate);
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

            if (top.candidate.fileId() >= 0 && rafs != null && fileColumns != null) {
                try {
                    SentenceData data = SentenceData.readTsvLineAt(
                            rafs[top.candidate.fileId()],
                            fileColumns[top.candidate.fileId()],
                            top.candidate.byteOffset());
                    if (data != null) {
                        addSentenceFeaturesToCorpus(data);
                    }
                } catch (IOException e) {
                    throw new UncheckedIOException(e);
                }
            } else {
                for (int id : top.candidate.featureIds()) {
                    addCorpusFeatureCount(id, 1);
                }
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
        System.out.println("Знойдзеныя .tsv файлы у каталогу: " + tsvFiles);
        List<String> errors = Collections.synchronizedList(new ArrayList<>());
        List<Candidate> newCandidates = Collections.synchronizedList(new ArrayList<>());
        SentenceData.TsvColumns[] fileColumns = new SentenceData.TsvColumns[tsvFiles.size()];
        for (int i = 0; i < tsvFiles.size(); i++) {
            final int fileId = i;
            Path tsvFile = tsvFiles.get(i);
            System.out.println("Чытанне файла: " + tsvFile);
            fileColumns[fileId] = SentenceData.readTsvHeader(tsvFile);
            SentenceData.readTsv(tsvFile, true, (byteOffset, s) -> {
                if (seenTexts.contains(s.text())) {
                    return;
                }
                try {
                    newCandidates.add(createCandidate(s, fileId, byteOffset));
                } catch (RuntimeException e) {
                    errors.add(e.getMessage() != null ? e.getMessage() : e.toString());
                }
            });
        }

        System.out.println("Прачытана новых унікальных радкоў-кандыдатаў з каталога: " + newCandidates.size());

        if (outputFile.getParent() != null) {
            Files.createDirectories(outputFile.getParent());
        }

        if (!errors.isEmpty()) {
            Path errorsFile = Path.of(outputFile.toString() + ".errors");
            Files.write(errorsFile, errors, StandardCharsets.UTF_8);
            System.out.println("Запісана памылак апрацоўкі радкоў у " + errorsFile + ": " + errors.size());
        }

        List<Candidate> allSelected;
        double firstScore;
        double lastScore;
        List<SentenceData> selectedSentences;
        RandomAccessFile[] rafs = new RandomAccessFile[tsvFiles.size()];
        try {
            for (int i = 0; i < tsvFiles.size(); i++) {
                rafs[i] = new RandomAccessFile(tsvFiles.get(i).toFile(), "r");
            }

            PriorityQueue<ScoredCandidate> candidateQueue = buildCandidateQueue(newCandidates, null);
            int wordsToSelect = (maxWords > 0) ? (maxWords - existingWords) : 0;
            SelectionResult result = selectFromQueue(candidateQueue, null, null, 0, wordsToSelect, rafs, fileColumns);
            allSelected = result.selected();
            firstScore = result.firstScore();
            lastScore = result.lastScore();

            selectedSentences = new ArrayList<>(allSelected.size());
            for (Candidate c : allSelected) {
                SentenceData data = SentenceData.readTsvLineAt(rafs[c.fileId()], fileColumns[c.fileId()], c.byteOffset());
                if (data != null) {
                    selectedSentences.add(data);
                }
            }
        } finally {
            for (RandomAccessFile raf : rafs) {
                if (raf != null) {
                    try {
                        raf.close();
                    } catch (IOException ignored) {
                    }
                }
            }
        }

        if (!selectedSentences.isEmpty() || !outputFileHasHeader) {
            Path targetDir = (outputFile.getParent() != null) ? outputFile.getParent() : Path.of(".");
            Path tempFile = Files.createTempFile(targetDir, outputFile.getFileName().toString() + ".", ".tmp");
            try {
                try (BufferedWriter writer = Files.newBufferedWriter(tempFile, StandardCharsets.UTF_8)) {
                    writer.write(SentenceData.TSV_HEADER);
                    writer.newLine();
                    for (SentenceData existing : existingLines) {
                        SentenceData.writeRow(writer, existing);
                    }
                    for (SentenceData selectedSentence : selectedSentences) {
                        SentenceData.writeRow(writer, selectedSentence);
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

        List<SentenceData> finalSentences = new ArrayList<>(existingLines.size() + selectedSentences.size());
        finalSentences.addAll(existingLines);
        finalSentences.addAll(selectedSentences);
        int[] finalWordLengths = new int[initialCandidates.size() + allSelected.size()];
        for (int i = 0; i < initialCandidates.size(); i++) {
            finalWordLengths[i] = initialCandidates.get(i).wordsCount();
        }
        for (int i = 0; i < allSelected.size(); i++) {
            finalWordLengths[initialCandidates.size() + i] = allSelected.get(i).wordsCount();
        }

        CorpusStatistics.printCorpusStats("канец працы", finalSentences, finalWordLengths, buildCorpusFeatureCountsMap());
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

        new CreateCorpusFromTexts(outputFile).generateCorpus(inputDir, (int) CorpusChart.WORDS_PER_MINUTE * 60 * hours);
    }
}
