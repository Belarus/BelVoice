package org.alex73.belvoice.ttscorpus.corpus;

import org.alex73.belvoice.ttscorpus.dictionary.FeatureExtractor;
import org.alex73.belvoice.ttscorpus.dictionary.G2PService;
import org.alex73.belvoice.ttscorpus.model.Feature;
import org.alex73.belvoice.ttscorpus.model.FeatureType;
import org.alex73.fanetyka.impl.FanetykaConfig;
import org.alex73.grammardb.GrammarDB2;
import org.alex73.grammardb.GrammarFinder;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.*;
import java.util.stream.Collectors;

/**
 * Модуль 2: стварэнне корпуса TTS з тэкставых файлаў па прагным алгарытме (Greedy Algorithm).
 * <p>
 * Як працуе праграма:
 * 1. Калі выніковы файл корпуса ўжо існуе, чытае з яго ўжо адабраныя радкі і падлічвае іх фанетычныя прыкметы.
 * 2. Рэкурсіўна чытае ўсе тэкставыя файлы з каталога {@code inputDir}, разбівае на радкі-кандыдаты
 *    і для кожнага радка выконвае транскрыпцыю праз BelG2P ({@link G2PService}) і вылучэнне прыкмет ({@link FeatureExtractor}).
 * 3. Прагны алгарытм ({@link #selectCorpus}) на кожным кроку выбірае радок з найбольшай узважанай карыснасцю
 *    (з улікам квадратычнага змяншэння вагі ўжо пакрытых дыфонаў і трыфонаў) і дадае яго ў корпус.
 * 4. Запісвае новаадабраныя радкі ў канец файла {@code outputFile}.
 * <p>
 * Заўвага: у бягучай рэалізацыі працуе незалежна ад Модуля 1 (не выкарыстоўвае {@code dictionary.tsv} і LLM).
 */
public class CreateCorpus {

    public static final Map<FeatureType, Double> DEFAULT_FEATURE_WEIGHTS = Map.of(
            FeatureType.DIPHONE, 100.0,
            FeatureType.TRIPHONE, 10.0
    );

    private final G2PService g2p;
    private final Map<FeatureType, Double> featureWeights;

    public record Candidate(String line, List<String> words, Set<Feature> features) {
    }

    private record SelectionResult(List<Candidate> selected, double firstScore, double lastScore,
                                   Map<Feature, Integer> corpusFeatureCounts) {
    }

    public CreateCorpus(G2PService g2p) {
        this(g2p, DEFAULT_FEATURE_WEIGHTS);
    }

    public CreateCorpus(G2PService g2p, Map<FeatureType, Double> featureWeights) {
        this.g2p = Objects.requireNonNull(g2p, "g2p");
        Map<FeatureType, Double> weights = new EnumMap<>(FeatureType.class);
        for (FeatureType type : FeatureType.values()) {
            weights.put(type, featureWeights.getOrDefault(type, 0.0));
        }
        this.featureWeights = Collections.unmodifiableMap(weights);
    }

    /**
     * Вылучае словы з радка. Можа быць перавызначаны ці пашыраны пазней.
     */
    public List<String> extractWords(String line) {
        if (line == null) {
            return Collections.emptyList();
        }
        String trimmed = line.trim();
        if (trimmed.isEmpty()) {
            return Collections.emptyList();
        }
        // Выдаляем нелітарныя знакі (акрамя націску \u0301, злучка і апострафа), разбіваем па прабелах
        String[] tokens = trimmed.split("[\\s\\p{Punct}&&[^-'\u0301]]+");
        List<String> words = new ArrayList<>(tokens.length);
        for (String t : tokens) {
            String w = t.trim();
            if (!w.isEmpty()) {
                words.add(w);
            }
        }
        return words;
    }

    /**
     * Стварае аб'ект Candidate для радка.
     */
    public Candidate createCandidate(String line) {
        String trimmed = line.trim();
        List<String> words = extractWords(trimmed);
        if (words.isEmpty()) {
            return null;
        }
        G2PService.PhoneticResult result = g2p.transcribe(words);
        Set<Feature> features = FeatureExtractor.extractFeatures(String.join(" ", words), result);
        return new Candidate(trimmed, words, features);
    }

    /**
     * Вылічвае карыснасць (score) кандыдата з улікам квадратычнага змяншэння вагі:
     * baseWeight / ((1 + count) * (1 + count)), нармалізаваную на колькасць слоў.
     */
    public double calculateScore(Candidate candidate, Map<Feature, Integer> corpusFeatureCounts) {
        if (candidate.words().isEmpty()) {
            return 0.0;
        }
        double totalWeight = 0.0;
        for (Feature f : candidate.features()) {
            double baseWeight = featureWeights.getOrDefault(f.type(), 0.0);
            if (baseWeight > 0.0) {
                int count = corpusFeatureCounts.getOrDefault(f, 0);
                long denom = (long) (1 + count) * (1 + count);
                totalWeight += (baseWeight / denom);
            }
        }
        return totalWeight / candidate.words().size();
    }

    /**
     * Выконвае прагны адбор сказаў-кандыдатаў.
     *
     * @param candidates       спіс кандыдатаў
     * @param initialLines     радкі, якія ўжо знаходзяцца ў корпусе
     * @param maxLinesToSelect максімальная колькасць новых радкоў для адбору (<= 0 без ліміту)
     * @return спіс новаадабраных радкоў
     */
    public List<Candidate> selectCorpus(Set<Candidate> candidates, Set<String> initialLines, int maxLinesToSelect) {
        List<Candidate> initialCandidates = parseInitialCandidates(initialLines);
        return selectCorpusWithStats(candidates, initialLines, initialCandidates, maxLinesToSelect).selected();
    }

    private List<Candidate> parseInitialCandidates(Set<String> initialLines) {
        List<Candidate> initialCandidates = new ArrayList<>();
        for (String line : initialLines) {
            if (line == null || line.isBlank()) {
                continue;
            }
            try {
                Candidate c = createCandidate(line);
                if (c != null) {
                    initialCandidates.add(c);
                }
            } catch (Exception e) {
                System.err.println("Failed to transcribe initial line: " + line + " (" + e.getMessage() + ")");
            }
        }
        return initialCandidates;
    }

    private SelectionResult selectCorpusWithStats(Set<Candidate> candidates, Set<String> initialLines,
                                                List<Candidate> initialCandidates, int maxLinesToSelect) {
        Map<Feature, Integer> corpusFeatureCounts = new HashMap<>();
        Set<String> corpusLines = new HashSet<>(initialLines);

        // Ініцыялізуем лічыльнікі прыкмет па існуючых радках
        for (Candidate c : initialCandidates) {
            for (Feature f : c.features()) {
                corpusFeatureCounts.merge(f, 1, Integer::sum);
            }
        }

        // Адсякаем кандыдатаў, якія ўжо прысутнічаюць у корпусе
        List<Candidate> pool = new ArrayList<>();
        for (Candidate c : candidates) {
            if (c != null && !corpusLines.contains(c.line())) {
                pool.add(c);
            }
        }

        List<Candidate> selected = new ArrayList<>();
        int targetCount = (maxLinesToSelect > 0) ? maxLinesToSelect : pool.size();
        double firstScore = 0.0;
        double lastScore = 0.0;

        while (!pool.isEmpty() && selected.size() < targetCount) {
            int bestIdx = -1;
            double bestScore = -1.0;

            for (int i = 0; i < pool.size(); i++) {
                Candidate c = pool.get(i);
                double score = calculateScore(c, corpusFeatureCounts);
                if (score > bestScore) {
                    bestScore = score;
                    bestIdx = i;
                }
            }

            if (bestIdx < 0 || bestScore <= 0.0) {
                // Больш няма сказаў з карыснымі прыкметамі
                break;
            }

            if (selected.isEmpty()) {
                firstScore = bestScore;
            }
            lastScore = bestScore;

            Candidate chosen = pool.remove(bestIdx);
            selected.add(chosen);
            corpusLines.add(chosen.line());
            for (Feature f : chosen.features()) {
                corpusFeatureCounts.merge(f, 1, Integer::sum);
            }
        }

        return new SelectionResult(selected, firstScore, lastScore, corpusFeatureCounts);
    }

    Set<Candidate> readText(Path file) {
        try {
            return Files.lines(file, StandardCharsets.UTF_8)
                    .map(line -> line.replaceAll("##.*", "").replaceAll("<[^>]+>", "").trim())
                    .filter(line -> !line.isEmpty())
                    .map(line -> {
                        try {
                            return createCandidate(line);
                        } catch (Exception e) {
                            throw new RuntimeException("Failed to transcribe line: " + line + " (" + e.getMessage() + ")", e);
                        }
                    })
                    .filter(Objects::nonNull)
                    .collect(Collectors.toSet());
        } catch (IOException e) {
            throw new UncheckedIOException("Failed to read file: " + file, e);
        }
    }

    /**
     * Стварае або дапаўняе корпус з каталога тэкстаў у файл.
     */
    public void generateCorpus(Path inputDir, Path outputFile, int maxLines) throws Exception {
        Set<String> existingLines;
        if (Files.exists(outputFile)) {
            existingLines = Files.readAllLines(outputFile, StandardCharsets.UTF_8).stream()
                    .map(String::trim)
                    .filter(line -> !line.isEmpty())
                    .collect(Collectors.toSet());
        } else {
            existingLines = new HashSet<>();
        }
        System.out.println("Існуючых радкоў у корпусе: " + existingLines.size());

        List<Candidate> initialCandidates = parseInitialCandidates(existingLines);
        Map<Feature, Integer> initialFeatureCounts = countFeatures(initialCandidates);
        printCorpusStats("пачатак, з " + outputFile.getFileName(), initialCandidates, initialFeatureCounts, Map.of());

        Set<Candidate> rawCandidateLines = Files.walk(inputDir)
                .filter(Files::isRegularFile)
                .flatMap(file -> readText(file).stream()).collect(Collectors.toSet());
        System.out.println("Прачытана унікальных радкоў-кандыдатаў з каталога: " + rawCandidateLines.size());

        rawCandidateLines.removeAll(existingLines);
        System.out.println("Пасля выдалення існуючых радкоў-кандыдатаў: " + rawCandidateLines.size());

        SelectionResult result = selectCorpusWithStats(rawCandidateLines, existingLines, initialCandidates, maxLines);
        List<Candidate> selected = result.selected();
        System.out.println("Адабрана новых радкоў: " + selected.size());

        if (outputFile.getParent() != null) {
            Files.createDirectories(outputFile.getParent());
        }

        try (BufferedWriter writer = Files.newBufferedWriter(
                outputFile,
                StandardCharsets.UTF_8,
                StandardOpenOption.CREATE,
                StandardOpenOption.APPEND)) {
            for (Candidate c : selected) {
                writer.write(c.line());
                writer.newLine();
            }
        }
        System.out.println("Запісана ў " + outputFile);

        List<Candidate> finalCandidates = new ArrayList<>(initialCandidates.size() + selected.size());
        finalCandidates.addAll(initialCandidates);
        finalCandidates.addAll(selected);

        Map<FeatureType, Set<Feature>> availableFeatures = collectAvailableFeatures(initialCandidates, rawCandidateLines);
        printCorpusStats("канец працы", finalCandidates, result.corpusFeatureCounts(), availableFeatures);
        if (!selected.isEmpty()) {
            System.out.printf(Locale.US, "Насычэнне адбору (score): першы=%.4f, апошні=%.4f%n",
                    result.firstScore(), result.lastScore());
        }
    }

    private static Map<Feature, Integer> countFeatures(List<Candidate> candidates) {
        Map<Feature, Integer> counts = new HashMap<>();
        for (Candidate c : candidates) {
            for (Feature f : c.features()) {
                counts.merge(f, 1, Integer::sum);
            }
        }
        return counts;
    }

    private static Map<FeatureType, Set<Feature>> collectAvailableFeatures(List<Candidate> initialCandidates,
                                                                           Set<Candidate> rawCandidates) {
        Map<FeatureType, Set<Feature>> available = new EnumMap<>(FeatureType.class);
        for (Candidate c : initialCandidates) {
            for (Feature f : c.features()) {
                available.computeIfAbsent(f.type(), k -> new HashSet<>()).add(f);
            }
        }
        for (Candidate c : rawCandidates) {
            for (Feature f : c.features()) {
                available.computeIfAbsent(f.type(), k -> new HashSet<>()).add(f);
            }
        }
        return available;
    }

    private static void printCorpusStats(String label, List<Candidate> corpusCandidates,
                                         Map<Feature, Integer> featureCounts,
                                         Map<FeatureType, Set<Feature>> availableFeatures) {
        System.out.println("=== Статыстыка корпуса (" + label + ") ===");
        if (corpusCandidates.isEmpty()) {
            System.out.println("Корпус пусты (0 радкоў).");
            return;
        }

        int totalWords = 0;
        int[] wordLengths = new int[corpusCandidates.size()];
        int[] charLengths = new int[corpusCandidates.size()];
        for (int i = 0; i < corpusCandidates.size(); i++) {
            Candidate c = corpusCandidates.get(i);
            int w = c.words().size();
            wordLengths[i] = w;
            charLengths[i] = c.line().length();
            totalWords += w;
        }
        Arrays.sort(wordLengths);
        Arrays.sort(charLengths);

        System.out.printf(Locale.US, "Радкоў: %d, слоў: %d%n", corpusCandidates.size(), totalWords);
        System.out.printf(Locale.US, "Даўжыня сказа (слоў): min=%d, median=%.1f, mean=%.2f, max=%d%n",
                wordLengths[0], median(wordLengths), (double) totalWords / corpusCandidates.size(),
                wordLengths[wordLengths.length - 1]);
        System.out.printf(Locale.US, "Даўжыня сказа (сімвалаў): min=%d, median=%.1f, max=%d%n",
                charLengths[0], median(charLengths), charLengths[charLengths.length - 1]);

        List<FeatureType> reportedTypes = List.of(FeatureType.DIPHONE, FeatureType.TRIPHONE, FeatureType.PHONETIC_RULE);
        for (FeatureType type : reportedTypes) {
            List<Integer> counts = new ArrayList<>();
            int count1 = 0;
            int count2to4 = 0;
            int count5plus = 0;
            for (Map.Entry<Feature, Integer> entry : featureCounts.entrySet()) {
                if (entry.getKey().type() == type) {
                    int cnt = entry.getValue();
                    counts.add(cnt);
                    if (cnt == 1) {
                        count1++;
                    } else if (cnt <= 4) {
                        count2to4++;
                    } else {
                        count5plus++;
                    }
                }
            }
            Set<Feature> poolFeatures = availableFeatures.getOrDefault(type, Set.of());
            if (counts.isEmpty() && poolFeatures.isEmpty()) {
                continue;
            }
            Collections.sort(counts);
            StringBuilder line = new StringBuilder();
            line.append("  ").append(type).append(": унікальных ").append(counts.size());
            if (!poolFeatures.isEmpty()) {
                double pct = 100.0 * counts.size() / poolFeatures.size();
                int uncovered = Math.max(0, poolFeatures.size() - counts.size());
                line.append(String.format(Locale.US, " / %d (%.1f%%, непакрытых=%d)",
                        poolFeatures.size(), pct, uncovered));
            }
            if (!counts.isEmpty()) {
                int[] arr = counts.stream().mapToInt(Integer::intValue).toArray();
                double mean = Arrays.stream(arr).average().orElse(0.0);
                int p90 = percentile(arr, 90);
                line.append(String.format(Locale.US,
                        ", частоты min=%d, median=%.1f, mean=%.2f, p90=%d, max=%d | паўтораў [=1: %d, 2..4: %d, >=5: %d]",
                        arr[0], median(arr), mean, p90, arr[arr.length - 1], count1, count2to4, count5plus));
            }
            System.out.println(line);
        }
    }

    private static double median(int[] sorted) {
        int n = sorted.length;
        if (n == 0) {
            return 0.0;
        }
        if (n % 2 == 1) {
            return sorted[n / 2];
        }
        return (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0;
    }

    private static int percentile(int[] sorted, int p) {
        int n = sorted.length;
        if (n == 0) {
            return 0;
        }
        int idx = (int) Math.ceil((p / 100.0) * n) - 1;
        return sorted[Math.max(0, Math.min(idx, n - 1))];
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2 || args.length > 3) {
            System.err.println("Usage: CreateCorpus <input-texts-dir> <output-corpus-file> [max-lines]");
            System.exit(1);
        }

        Path inputDir = Path.of(args[0]);
        Path outputFile = Path.of(args[1]);
        int maxLines = (args.length == 3) ? Integer.parseInt(args[2]) : 0;

        CreateCorpus corpusCreator = new CreateCorpus(new G2PService());
        corpusCreator.generateCorpus(inputDir, outputFile, maxLines);
    }
}
