package org.alex73.belvoice.ttscorpus.corpus_llm;

import org.alex73.belvoice.ttscorpus.corpus_texts.CreateCorpusFromTexts;
import org.alex73.belvoice.ttscorpus.corpus_texts.CreateCorpusFromTexts.Candidate;
import org.alex73.belvoice.ttscorpus.g2p.FeatureExtractor;
import org.alex73.belvoice.ttscorpus.g2p.G2PBelVoiceClient;
import org.alex73.belvoice.ttscorpus.model.CorpusScoring;
import org.alex73.belvoice.ttscorpus.model.Feature;
import org.alex73.belvoice.ttscorpus.model.FeatureType;
import org.alex73.belvoice.ttscorpus.model.G2PResult;
import org.alex73.belvoice.ttscorpus.model.SentenceData;
import org.alex73.belvoice.ttscorpus.statistics.CorpusChart;
import org.alex73.belvoice.ttscorpus.statistics.CorpusStatistics;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.*;
import java.util.regex.Pattern;

/**
 * Модуль 2: стварэнне або дапаўненне корпуса TTS з дапамогай LLM па REST.
 * <p>
 * Як працуе праграма:
 * 1. Чытае існуючы корпус {@code outputFile} (калі ён ужо ёсць) і слоўнік {@link Dictionary}.
 * 2. На кожным кроку вызначае 10–20 дыфонаў (у межах слова і праз мяжу слова), якіх найбольш не хапае ў корпусе.
 * 3. Для дыфонаў у межах слова выпадкова выбірае слова са слоўніка, для дыфонаў праз мяжу слова — выпадковае
 *    значэнне поля {@code GROUP} (канчатак першага слова + пачатак другога слова).
 * 4. Генеруе праз {@link LLMClient} сказы, адкідвае сказы без патрэбных слоў ці злучэнняў, правярае прынятыя
 *    сказы праз {@link G2PBelVoiceClient} і дадае іх у корпус.
 */
public class CreateCorpusFromLLM {
    public static final String LLM_GROUP = "LLM";
    public static final int DEFAULT_DIPHONES_PER_PROMPT = 15;
    public static final int DEFAULT_VARIANTS_PER_STEP = 1;
    public static final int DEFAULT_MAX_CONSECUTIVE_EMPTY_STEPS = 20;

    private static final String STRESS = "\u0301";
    private static final Pattern LIST_PREFIX = Pattern.compile("^\\s*(?:\\d+[.)]|[-•*])\\s+");
    private static final Pattern LATIN_OR_DIGIT = Pattern.compile("[A-Za-z0-9]");
    private static final Pattern APOSTROPHE_VARIANTS = Pattern.compile("[\u02BC\u2019']");
    private static final Pattern NON_WORD_CHARS = Pattern.compile("[^\\-\u0400-\u04FF']+");
    private static final Pattern WHITESPACE = Pattern.compile("\\s+");

    private static final String SYSTEM_PROMPT =
            "Ты — прафесійны беларускі рэдактар і лінгвіст, які складае кароткія тэксты для агучкі дыктарам (TTS).";

    private static final String PROMPT_BODY = """
            ЗАДАЧА: Для спісу слоў і злучэнняў, пададзеных ніжэй, зрабі натуральныя, граматычна і стылістычна бездакорныя беларускія сказы.
            Па магчымасці, не варта ствараць для кожнага слова ці злучэння асобны сказ.
            Лепш спрабуй аб'ядноўваць некалькі слоў і злучэнняў у сказы, каб яны гучалі натуральна і не былі перагружаныя.

            Злучэнне ўяўляе сабой канчатак аднаго слова і пачатак наступнага слова, якія ўтвараюць фанетычную сувязь на стыку.
            Самі словы могуць быць любымі, але на стыку павінна быць менавіта гэтае злучэнне, падзеленае толькі прагалам (знакі пунктуацыі паміж словамі ў злучэнні забароненыя).
            Напрыклад, у злучэнні "йа мо" першае слова можа быць "беларускай", ці "англійскай", а другое слова можа быць "мовай" або "морквай".
            У выніку атрымліваюцца сказы, якія ўтрымліваюць гэтыя словы на стыку.

            СТРОГІЯ ПРАВІЛЫ:
            1. Дакладнае захаванне словаформ:
               - Выкарыстай УСЕ зададзеныя словы ў іх ДАКЛАДНАЙ форме (не мяняй склон, лік, род, час, літары).
               - Выкарыстай УСЕ зададзеныя злучэнні ў іх ДАКЛАДНАЙ форме (не мяняй літары, не перастаўляй парадак слоў).
            2. Не дадавай слоў-паразітаў і шаблонных уступаў ("Сёння я...", "У гэты дзень...", "Можна сказаць...", "Вядома, што..."). Кожнае дадатковае слова ў сказе мусіць быць толькі неабходнай сэнсавай звязкай.
            3. Чысціня мовы і агучвальнасць:
               - Пішы выключна літаратурнай беларускай мовай (без русізмаў, калек і трасянкі).
               - Сказ павінен быць сэнсавым і па магчымасці лёгкім для прачытання ўголас (не рабі абсурдных хуткагаворак).
               - Забаронена выкарыстоўваць абрэвіятуры, лацінку, дужкі і двукоссі. Усе лічбы — толькі словамі, калі яны патрэбны.
            4. Разнастайнасць інтанацый: чаргуй звычайныя сцвярджальныя сказы, пытанні (?) і кароткія клічныя рэплікі (!).

            ФАРМАТ ВЫВАДУ: ТОЛЬКІ створаныя сказы (па адным сказе на радку) без ніякіх тлумачэнняў і нумарацыі.""";

    private record NeededDiphone(String diphone, boolean boundary, double weight) {
    }

    record TargetSelection(List<String> words, List<String> groups) {
        boolean isEmpty() {
            return words.isEmpty() && groups.isEmpty();
        }
    }

    private record EvaluatedVariant(List<Candidate> candidates, List<SentenceData> rows,
                                    double totalGain, double averageScore) {
    }

    private final Dictionary dictionary;
    private final Path outputFile;
    private final G2PBelVoiceClient g2p;
    private final LLMClient llm;
    private final Map<FeatureType, Double> featureWeights;
    private final int diphonesPerPrompt;
    private final int variantsPerStep;
    private final int maxConsecutiveEmptySteps;
    private final Random random;

    private final CreateCorpusFromTexts wordCounter = new CreateCorpusFromTexts();
    private final List<SentenceData> corpusRows = new ArrayList<>();
    private final List<Candidate> corpusCandidates = new ArrayList<>();
    private final Set<String> seenTexts = new HashSet<>();
    private final Map<Feature, Integer> corpusFeatureCounts = new HashMap<>();
    private boolean outputFileHasHeader = false;

    public CreateCorpusFromLLM(Path dictionaryFile, Path outputFile, G2PBelVoiceClient g2p, LLMClient llm)
            throws IOException {
        this(new Dictionary(Objects.requireNonNull(dictionaryFile, "dictionaryFile")),
                outputFile, g2p, llm,
                CorpusScoring.DEFAULT_FEATURE_WEIGHTS,
                DEFAULT_DIPHONES_PER_PROMPT, DEFAULT_VARIANTS_PER_STEP, DEFAULT_MAX_CONSECUTIVE_EMPTY_STEPS, new Random());
    }

    public CreateCorpusFromLLM(Dictionary dictionary, Path outputFile, G2PBelVoiceClient g2p, LLMClient llm,
                               Map<FeatureType, Double> featureWeights,
                               int diphonesPerPrompt, int variantsPerStep, int maxConsecutiveEmptySteps, Random random) {
        this.dictionary = Objects.requireNonNull(dictionary, "dictionary");
        this.outputFile = Objects.requireNonNull(outputFile, "outputFile");
        this.g2p = Objects.requireNonNull(g2p, "g2p");
        this.llm = Objects.requireNonNull(llm, "llm");

        this.featureWeights = CorpusScoring.normalizeWeights(featureWeights);
        this.diphonesPerPrompt = Math.max(1, diphonesPerPrompt);
        this.variantsPerStep = Math.max(1, variantsPerStep);
        this.maxConsecutiveEmptySteps = Math.max(1, maxConsecutiveEmptySteps);
        this.random = Objects.requireNonNull(random, "random");

        loadExistingCorpus();
    }

    private void loadExistingCorpus() {
        if (Files.exists(outputFile)) {
            List<SentenceData> read = SentenceData.readTsv(outputFile);
            outputFileHasHeader = read != null;
            if (read != null) {
                for (SentenceData row : read) {
                    if (row != null) {
                        corpusRows.add(row);
                        if (row.text() != null) {
                            seenTexts.add(row.text());
                        }
                    }
                }
            }
        }
        System.out.println("Існуючых радкоў у корпусе: " + corpusRows.size());

        corpusCandidates.addAll(corpusRows.parallelStream()
                .map(wordCounter::createCandidate)
                .toList());

        corpusFeatureCounts.clear();
        for (SentenceData row : corpusRows) {
            for (Map.Entry<Feature, Integer> entry : FeatureExtractor.extractFeatureCounts(row).entrySet()) {
                corpusFeatureCounts.merge(entry.getKey(), entry.getValue(), Integer::sum);
            }
        }

        String fileName = outputFile.getFileName() != null ? outputFile.getFileName().toString() : "";
        CorpusStatistics.printCorpusStats("пачатак, з " + fileName,
                corpusRows,
                corpusCandidates.stream().mapToInt(Candidate::wordsCount).toArray(),
                corpusFeatureCounts);
    }

    public void generateCorpus(int maxWords) throws Exception {
        int currentWords = corpusCandidates.stream().mapToInt(Candidate::wordsCount).sum();
        if (maxWords > 0 && currentWords >= maxWords) {
            System.out.println("Корпус ужо змяшчае дастатковую колькасць слоў: " + currentWords + " >= " + maxWords);
            return;
        }

        if (outputFile.getParent() != null) {
            Files.createDirectories(outputFile.getParent());
        }
        if (!outputFileHasHeader) {
            saveCorpusAtomically();
        }

        int initialCount = corpusCandidates.size();
        double firstScore = 0.0;
        double lastScore = 0.0;
        int consecutiveEmptySteps = 0;
        int step = 0;

        while ((maxWords <= 0 || currentWords < maxWords) && consecutiveEmptySteps < maxConsecutiveEmptySteps) {
            TargetSelection targets = selectTargets();
            if (targets.isEmpty()) {
                System.out.println("У слоўніку не засталося новых слоў ці злучэнняў для пакрыцця дыфонаў.");
                break;
            }
            step++;

            System.out.printf(Locale.US, "Крок %d: словы=%s, злучэнні=%s%n", step, targets.words(), targets.groups());

            String prompt = buildPrompt(targets.words(), targets.groups());
            EvaluatedVariant bestVariant = generateBestVariant(targets, prompt);

            if (bestVariant == null || bestVariant.candidates().isEmpty()) {
                consecutiveEmptySteps++;
                System.out.printf(Locale.US, "Крок %d: словы=%s, злучэнні=%s -> падыходзячых сказаў не атрымана (%d/%d)%n",
                        step, targets.words(), targets.groups(), consecutiveEmptySteps, maxConsecutiveEmptySteps);
                continue;
            }

            consecutiveEmptySteps = 0;
            int addedInStep = 0;
            for (int i = 0; i < bestVariant.candidates().size(); i++) {
                Candidate c = bestVariant.candidates().get(i);
                SentenceData row = bestVariant.rows().get(i);
                if (maxWords > 0 && currentWords >= maxWords) {
                    break;
                }
                if (!seenTexts.add(row.text())) {
                    continue;
                }
                double sentenceScore = calculateSentenceScore(c, corpusFeatureCounts);
                if (sentenceScore <= 0.0) {
                    continue;
                }
                if (corpusCandidates.size() == initialCount) {
                    firstScore = sentenceScore;
                }
                lastScore = sentenceScore;

                corpusRows.add(row);
                corpusCandidates.add(c);
                currentWords += c.wordsCount();
                addedInStep++;
                for (Map.Entry<Feature, Integer> entry : FeatureExtractor.extractFeatureCounts(row).entrySet()) {
                    corpusFeatureCounts.merge(entry.getKey(), entry.getValue(), Integer::sum);
                }
            }

            if (addedInStep > 0) {
                saveCorpusAtomically();
                System.out.printf(Locale.US,
                        "Крок %d: словы=%s, злучэнні=%s -> дададзена %d сказаў (gain=%.2f, усяго слоў=%d)%n",
                        step, targets.words(), targets.groups(), addedInStep, bestVariant.totalGain(), currentWords);
            } else {
                consecutiveEmptySteps++;
            }
        }

        CorpusStatistics.printCorpusStats("канец працы",
                corpusRows,
                corpusCandidates.stream().mapToInt(Candidate::wordsCount).toArray(),
                corpusFeatureCounts);
        int addedTotal = corpusCandidates.size() - initialCount;
        System.out.println("Адабрана і запісана новых сказаў у " + outputFile + ": " + addedTotal);
        if (addedTotal > 0) {
            System.out.printf(Locale.US,
                    "Карыснасць дададзеных сказаў: першы сказ = %.4f, апошні = %.4f%n",
                    firstScore, lastScore);
        }
    }

    /**
     * Вызначае да {@code diphonesPerPrompt} дыфонаў (у межах слова і праз мяжу слова), якіх найбольш
     * не хапае ў корпусе, і выпадкова падбірае для іх словы (у межах слова) і групы GROUP (праз мяжу слова).
     */
    TargetSelection selectTargets() {
        List<NeededDiphone> needed = new ArrayList<>();
        for (Map.Entry<String, List<String>> entry : dictionary.diphoneWords.entrySet()) {
            if (!entry.getValue().isEmpty()) {
                String diphone = entry.getKey();
                double weight = CorpusScoring.calculateFeatureWeight(
                        new Feature(FeatureType.DIPHONE, diphone), corpusFeatureCounts, featureWeights);
                if (weight > 0.0) {
                    needed.add(new NeededDiphone(diphone, false, weight));
                }
            }
        }
        for (Map.Entry<String, List<String>> entry : dictionary.diphoneGroups.entrySet()) {
            if (!entry.getValue().isEmpty()) {
                String diphone = entry.getKey();
                double weight = CorpusScoring.calculateFeatureWeight(
                        new Feature(FeatureType.DIPHONE, diphone), corpusFeatureCounts, featureWeights);
                if (weight > 0.0) {
                    needed.add(new NeededDiphone(diphone, true, weight));
                }
            }
        }

        // Перамешваем перад сартаваннем па вазе, каб сярод дыфонаў з аднолькавай
        // патрэбай выбар быў выпадковым і не паўтараўся на кожным кроку.
        Collections.shuffle(needed, random);
        needed.sort((a, b) -> Double.compare(b.weight(), a.weight()));

        List<String> targetWords = new ArrayList<>();
        List<String> targetGroups = new ArrayList<>();
        Set<String> seenWords = new HashSet<>();
        Set<String> seenGroups = new HashSet<>();
        int selectedDiphones = 0;

        for (NeededDiphone nd : needed) {
            if (selectedDiphones >= diphonesPerPrompt) {
                break;
            }
            if (nd.boundary()) {
                String pickedGroup = pickRandomClean(dictionary.getGroupsByDiphone(nd.diphone()), seenGroups);
                if (pickedGroup != null) {
                    seenGroups.add(pickedGroup);
                    targetGroups.add(pickedGroup);
                    selectedDiphones++;
                }
            } else {
                String pickedWord = pickRandomClean(dictionary.getSingleWordsByDiphone(nd.diphone()), seenWords);
                if (pickedWord != null) {
                    seenWords.add(pickedWord);
                    targetWords.add(pickedWord);
                    selectedDiphones++;
                }
            }
        }
        return new TargetSelection(targetWords, targetGroups);
    }

    private String pickRandomClean(List<String> entries, Set<String> alreadySelectedClean) {
        if (entries == null || entries.isEmpty()) {
            return null;
        }
        int attempts = Math.min(entries.size() * 2, 10);
        for (int i = 0; i < attempts; i++) {
            String clean = cleanDictionaryEntry(entries.get(random.nextInt(entries.size())));
            if (!clean.isEmpty() && !alreadySelectedClean.contains(clean)) {
                return clean;
            }
        }
        int start = random.nextInt(entries.size());
        for (int i = 0; i < entries.size(); i++) {
            String clean = cleanDictionaryEntry(entries.get((start + i) % entries.size()));
            if (!clean.isEmpty() && !alreadySelectedClean.contains(clean)) {
                return clean;
            }
        }
        return null;
    }

    static String cleanDictionaryEntry(String entry) {
        if (entry == null) {
            return "";
        }
        return entry.replace(STRESS, "").trim();
    }

    static String buildPrompt(List<String> targetWords, List<String> targetGroups) {
        StringBuilder sb = new StringBuilder(PROMPT_BODY);
        if (!targetWords.isEmpty()) {
            sb.append("\n\nСЛОВЫ ДЛЯ СТВАРЭННЯ СКАЗАЎ: ").append(String.join(", ", targetWords));
        }
        if (!targetGroups.isEmpty()) {
            sb.append("\n\nЗЛУЧЭННІ ДЛЯ СТВАРЭННЯ СКАЗАЎ: ").append(String.join(", ", targetGroups));
        }
        return sb.toString();
    }

    private EvaluatedVariant generateBestVariant(TargetSelection targets, String prompt) {
        EvaluatedVariant best = null;
        for (int v = 0; v < variantsPerStep; v++) {
            String response;
            try {
                response = llm.generate(SYSTEM_PROMPT, prompt);
            } catch (Exception e) {
                System.err.println("Памылка звароту да LLM (варыянт " + (v + 1) + "): " + e.getMessage());
                continue;
            }

            List<String> sentences = parseSentences(response);
            if (sentences.isEmpty()) {
                continue;
            }

            List<String> matchedSentences = new ArrayList<>();
            for (String sentence : sentences) {
                if (containsAnyTarget(sentence, targets.words(), targets.groups())) {
                    matchedSentences.add(sentence);
                } else {
                    System.out.println("Адкінулі сказ \"" + sentence + "\" бо ў ім няма патрэбных слоў ці злучэнняў");
                }
            }
            if (matchedSentences.isEmpty()) {
                continue;
            }

            EvaluatedVariant evaluated = evaluateVariant(matchedSentences);
            if (evaluated != null && !evaluated.candidates().isEmpty()) {
                if (best == null
                        || evaluated.totalGain() > best.totalGain()
                        || (evaluated.totalGain() == best.totalGain() && evaluated.averageScore() > best.averageScore())) {
                    best = evaluated;
                }
            }
        }
        return best;
    }

    static boolean containsAnyTarget(String sentence, List<String> targetWords, List<String> targetGroups) {
        String normalizedSentence = normalizeForMatch(sentence);
        if (normalizedSentence.isEmpty()) {
            return false;
        }
        Set<String> sentenceWords = extractNormalizedWords(normalizedSentence);
        for (String word : targetWords) {
            String nw = normalizeForMatch(word);
            if (!nw.isEmpty() && sentenceWords.contains(nw)) {
                return true;
            }
        }
        for (String group : targetGroups) {
            String ng = normalizeForMatch(group);
            if (ng.isEmpty()) {
                continue;
            }
            if (ng.indexOf(' ') >= 0) {
                if (normalizedSentence.contains(ng)) {
                    return true;
                }
            } else if (sentenceWords.contains(ng)) {
                return true;
            }
        }
        return false;
    }

    private static String normalizeForMatch(String text) {
        if (text == null || text.isEmpty()) {
            return "";
        }
        String noStress = text.replace(STRESS, "");
        String unifiedApostrophe = APOSTROPHE_VARIANTS.matcher(noStress).replaceAll("'");
        String lower = unifiedApostrophe.toLowerCase(Locale.ROOT);
        return WHITESPACE.matcher(lower).replaceAll(" ").trim();
    }

    private static Set<String> extractNormalizedWords(String normalizedSentence) {
        Set<String> words = new HashSet<>();
        for (String token : NON_WORD_CHARS.split(normalizedSentence)) {
            String trimmed = trimEdgePunctuation(token);
            if (!trimmed.isEmpty()) {
                words.add(trimmed);
            }
        }
        return words;
    }

    private static String trimEdgePunctuation(String token) {
        int start = 0;
        int end = token.length();
        while (start < end && (token.charAt(start) == '-' || token.charAt(start) == '\'')) {
            start++;
        }
        while (end > start && (token.charAt(end - 1) == '-' || token.charAt(end - 1) == '\'')) {
            end--;
        }
        return token.substring(start, end);
    }

    private EvaluatedVariant evaluateVariant(List<String> sentences) {
        Map<Feature, Integer> simCounts = new HashMap<>(corpusFeatureCounts);
        Set<String> localSeen = new HashSet<>(seenTexts);
        List<Candidate> accepted = new ArrayList<>();
        List<SentenceData> acceptedRows = new ArrayList<>();
        double totalGain = 0.0;
        int totalWords = 0;

        for (String sentence : sentences) {
            try {
                G2PResult result = g2p.transcribe(sentence);
                String normalizedText = (result.normalizedText() != null && !result.normalizedText().isBlank())
                        ? result.normalizedText()
                        : sentence;
                if (!localSeen.add(normalizedText)) {
                    continue;
                }
                SentenceData data = new SentenceData(normalizedText);
                data.setGroup(LLM_GROUP);
                FeatureExtractor.fillFeatures(data, result);

                Candidate candidate = wordCounter.createCandidate(data);
                if (candidate.wordsCount() <= 0) {
                    continue;
                }
                double marginalGain = calculateMarginalGain(candidate, simCounts);
                if (marginalGain <= 0.0) {
                    continue;
                }
                accepted.add(candidate);
                acceptedRows.add(data);
                totalGain += marginalGain;
                totalWords += candidate.wordsCount();
                for (Map.Entry<Feature, Integer> entry : FeatureExtractor.extractFeatureCounts(data).entrySet()) {
                    simCounts.merge(entry.getKey(), entry.getValue(), Integer::sum);
                }
            } catch (Exception e) {
                System.err.println("Памылка G2P для сказа '" + sentence + "': " + e.getMessage());
            }
        }

        if (accepted.isEmpty() || totalWords == 0) {
            return null;
        }
        return new EvaluatedVariant(accepted, acceptedRows, totalGain, totalGain / totalWords);
    }

    private double calculateMarginalGain(Candidate candidate, Map<Feature, Integer> counts) {
        return CorpusScoring.calculateTotalWeight(candidate.featureIds(), counts, wordCounter.getFeatureRegistry(), featureWeights);
    }

    private double calculateSentenceScore(Candidate candidate, Map<Feature, Integer> counts) {
        return CorpusScoring.calculateScore(candidate.featureIds(), candidate.wordsCount(), counts, wordCounter.getFeatureRegistry(), featureWeights);
    }

    static List<String> parseSentences(String response) {
        if (response == null || response.isBlank()) {
            return List.of();
        }
        List<String> result = new ArrayList<>();
        String[] lines = response.split("\\R");
        for (String raw : lines) {
            String line = raw.trim();
            if (line.isEmpty() || line.startsWith("```")) {
                continue;
            }
            line = LIST_PREFIX.matcher(line).replaceFirst("").trim();
            if (line.isEmpty() || LATIN_OR_DIGIT.matcher(line).find()) {
                continue;
            }
            result.add(line);
        }
        return result;
    }

    private void saveCorpusAtomically() throws IOException {
        Path targetDir = outputFile.getParent() != null ? outputFile.getParent() : Path.of(".");
        Path tempFile = Files.createTempFile(targetDir, outputFile.getFileName().toString() + ".", ".tmp");
        try {
            try (BufferedWriter writer = Files.newBufferedWriter(tempFile, StandardCharsets.UTF_8)) {
                writer.write(SentenceData.TSV_HEADER);
                writer.newLine();
                for (SentenceData row : corpusRows) {
                    SentenceData.writeRow(writer, row);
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

    public static void main(String[] args) throws Exception {
        if (args.length < 2 || args.length > 3) {
            System.err.println("Usage: CreateCorpusFromLLM <dictionary.tsv> <output-corpus-file> [hours]");
            System.exit(1);
        }

        Path dictionaryFile = Path.of(args[0]);
        Path outputFile = Path.of(args[1]);
        double hours = (args.length == 3) ? Double.parseDouble(args[2]) : 0.0;
        int maxWords = (hours > 0.0) ? (int) Math.round(CorpusChart.WORDS_PER_MINUTE * 60.0 * hours) : 0;

        new CreateCorpusFromLLM(dictionaryFile, outputFile, new G2PBelVoiceClient(), new LLMClient()).generateCorpus(maxWords);
    }
}

