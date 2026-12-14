package org.alex73.belvoice.ttscorpus.corpus_texts;

import org.alex73.belvoice.ttscorpus.g2p.FeatureExtractor;
import org.alex73.belvoice.ttscorpus.model.Feature;
import org.alex73.belvoice.ttscorpus.model.FeatureType;
import org.alex73.belvoice.ttscorpus.model.G2PResult;
import org.alex73.belvoice.ttscorpus.model.SentenceData;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

class CreateCorpusTest {

    private static SentenceData wordData(String text, String transcription, String... rules) {
        SentenceData data = new SentenceData(text);
        FeatureExtractor.fillFeatures(data, new G2PResult(text, transcription, List.of(rules)));
        return data;
    }

    @Test
    void extractWordsCount() {
        CreateCorpus corpus = new CreateCorpus();

        int count = corpus.extractWordsCount("  Прывітанне, свет! Як справы?  ");
        assertEquals(4, count);

        int countWithAccents = corpus.extractWordsCount("до\u0301ждж ідзе\u0301, дзе\u0301ці.");
        assertEquals(3, countWithAccents);

        assertEquals(0, corpus.extractWordsCount(""));
        assertEquals(0, corpus.extractWordsCount(null));
    }

    @Test
    void quadraticWeightDecay() {
        CreateCorpus corpus = new CreateCorpus();

        Feature d1 = new Feature(FeatureType.DIPHONE, "d1");
        Feature t1 = new Feature(FeatureType.TRIPHONE, "t1");

        CreateCorpus.Candidate c = new CreateCorpus.Candidate(new SentenceData("line"), 1, Set.of(d1, t1));

        Map<Feature, Integer> counts = new HashMap<>();
        // count = 0: diphone (100 / 1^2) + triphone (10 / 1^2) = 110.0
        double score0 = corpus.calculateScore(c, counts);
        assertEquals(110.0, score0, 1e-6);

        // count = 1: diphone (100 / 2^2 = 25.0) + triphone (10 / 2^2 = 2.5) = 27.5
        counts.put(d1, 1);
        counts.put(t1, 1);
        double score1 = corpus.calculateScore(c, counts);
        assertEquals(27.5, score1, 1e-6);

        // count = 2: diphone (100 / 3^2 = 11.111...) + triphone (10 / 3^2 = 1.111...)
        counts.put(d1, 2);
        counts.put(t1, 2);
        double score2 = corpus.calculateScore(c, counts);
        assertEquals(110.0 / 9.0, score2, 1e-6);
    }

    @Test
    void diphoneNormalization() {
        CreateCorpus corpus = new CreateCorpus();

        Feature d1 = new Feature(FeatureType.DIPHONE, "d1");
        Feature d2 = new Feature(FeatureType.DIPHONE, "d2");
        Feature t1 = new Feature(FeatureType.TRIPHONE, "t1");

        CreateCorpus.Candidate oneDiphone = new CreateCorpus.Candidate(
                new SentenceData("w1"), 1, Set.of(d1),
                Map.of(d1, 1));
        CreateCorpus.Candidate twoDipphones = new CreateCorpus.Candidate(
                new SentenceData("w1 w2"), 2, Set.of(d1, d2, t1),
                Map.of(d1, 1, d2, 1, t1, 1));

        Map<Feature, Integer> counts = new HashMap<>();
        assertEquals(100.0, corpus.calculateScore(oneDiphone, counts), 1e-6);
        assertEquals(105.0, corpus.calculateScore(twoDipphones, counts), 1e-6);
    }

    @Test
    void repeatedFeatureOccurrencesAreIncludedInScore() {
        CreateCorpus corpus = new CreateCorpus();

        Feature d1 = new Feature(FeatureType.DIPHONE, "d1");
        Feature t1 = new Feature(FeatureType.TRIPHONE, "t1");

        CreateCorpus.Candidate repeated = new CreateCorpus.Candidate(
                new SentenceData("abab"), 1, Set.of(d1, t1),
                Map.of(d1, 2, t1, 2));

        Map<Feature, Integer> counts = new HashMap<>();
        assertEquals(2, repeated.diphoneCount());
        // 2 * (100 / 1^2) + 2 * (10 / 1^2), normalized by 2 diphones = 110
        assertEquals(110.0, corpus.calculateScore(repeated, counts), 1e-6);
    }

    @Test
    void lineDeduplicationAndResumingExistingFile(@TempDir Path tempDir) throws Exception {
        CreateCorpus corpus = new CreateCorpus();

        Path inputDir = tempDir.resolve("input");
        Files.createDirectories(inputDir);
        Path f1 = inputDir.resolve("texts1.tsv");
        Path f2 = inputDir.resolve("texts2.tsv");
        Path ignoredTxt = inputDir.resolve("texts1.txt");

        SentenceData w1 = wordData("адзін", "ab");
        SentenceData w2 = wordData("два", "bʋ");
        SentenceData w3 = wordData("тры", "ʋa");

        // Candidates contain duplicate lines across/within TSV files and a line already in existing output file
        SentenceData.writeTsv(f1, List.of(w1, w2, w1));
        SentenceData.writeTsv(f2, List.of(w3));
        Files.writeString(ignoredTxt, "чатыры\n");

        Path outputFile = tempDir.resolve("corpus.tsv");
        // Output file already exists with row "адзін"
        SentenceData.writeTsv(outputFile, List.of(w1));

        new CreateCorpus(outputFile).generateCorpus(inputDir, 0);

        List<SentenceData> outputRows = SentenceData.readTsv(outputFile);
        assertNotNull(outputRows);
        assertEquals(3, outputRows.size());
        assertEquals("адзін", outputRows.get(0).text());

        List<String> texts = outputRows.stream().map(SentenceData::text).toList();
        assertTrue(texts.contains("два"));
        assertTrue(texts.contains("тры"));

        // No line occurs more than once
        assertEquals(texts.size(), new HashSet<>(texts).size());
    }

    @Test
    void maxWordsLimitsTotalWordsAcrossRuns(@TempDir Path tempDir) throws Exception {
        CreateCorpus corpus = new CreateCorpus();

        Path inputDir = tempDir.resolve("input");
        Files.createDirectories(inputDir);
        SentenceData w1 = wordData("адзін два", "ab");
        SentenceData w2 = wordData("тры чатыры", "bʋ");
        SentenceData w3 = wordData("пяць шэсць", "ʋɣ");
        SentenceData w4 = wordData("сем восем", "ɣa");
        SentenceData w5 = wordData("дзевяць дзесяць", "aʋ");
        SentenceData.writeTsv(inputDir.resolve("texts.tsv"), List.of(w1, w2, w3, w4, w5));

        Path outputFile = tempDir.resolve("corpus.tsv");
        SentenceData.writeTsv(outputFile, List.of(w1));

        // Target total is 6 words in outputFile (2 existing + 4 new = 3 rows total)
        new CreateCorpus(outputFile).generateCorpus(inputDir, 6);

        List<SentenceData> outputRows = SentenceData.readTsv(outputFile);
        assertNotNull(outputRows);
        assertEquals(3, outputRows.size());
        assertEquals("адзін два", outputRows.get(0).text());
        int totalWords = outputRows.stream().mapToInt(r -> corpus.extractWordsCount(r.text())).sum();
        assertEquals(6, totalWords);

        // Running again with same maxWords adds nothing
        new CreateCorpus(outputFile).generateCorpus(inputDir, 6);
        assertEquals(3, SentenceData.readTsv(outputFile).size());
    }

    @Test
    void createsNewOutputTsvWhenMissing(@TempDir Path tempDir) throws Exception {
        CreateCorpus corpus = new CreateCorpus();

        Path inputDir = tempDir.resolve("input");
        Files.createDirectories(inputDir);
        SentenceData w1 = wordData("адзін", "ab");
        SentenceData w2 = wordData("два", "bʋ");
        SentenceData w3 = wordData("тры", "ʋɣ");
        SentenceData.writeTsv(inputDir.resolve("texts.tsv"), List.of(w1, w2, w3));

        Path outputFile = tempDir.resolve("out/corpus.tsv");
        new CreateCorpus(outputFile).generateCorpus(inputDir, 2);

        List<String> rawLines = Files.readAllLines(outputFile);
        assertEquals(3, rawLines.size());
        assertEquals(SentenceData.TSV_HEADER, rawLines.get(0));

        List<SentenceData> outputRows = SentenceData.readTsv(outputFile);
        assertNotNull(outputRows);
        assertEquals(2, outputRows.size());
    }

    @Test
    void greedySelectionPrioritizesNewFeaturesAcrossBatches() {
        CreateCorpus corpus = new CreateCorpus();

        Feature d1 = new Feature(FeatureType.DIPHONE, "d1");
        Feature d2 = new Feature(FeatureType.DIPHONE, "d2");
        Feature d3 = new Feature(FeatureType.DIPHONE, "d3");

        CreateCorpus.Candidate c1 = new CreateCorpus.Candidate(new SentenceData("line1"), 1, Set.of(d1, d2));
        CreateCorpus.Candidate c2 = new CreateCorpus.Candidate(new SentenceData("line2"), 1, Set.of(d1));
        CreateCorpus.Candidate c3 = new CreateCorpus.Candidate(new SentenceData("line3"), 1, Set.of(d3));

        List<CreateCorpus.Candidate> pool = new ArrayList<>(List.of(c1, c2, c3));

        // Batch 1 (N=1): c1 has 2 new diphones (score 200 / 2 = 100)
        List<CreateCorpus.Candidate> batch1 = corpus.selectCorpusWithStats(pool, 1).selected();
        assertEquals(1, batch1.size());
        assertEquals("line1", batch1.get(0).data().text());
        assertEquals(2, pool.size());

        // Batch 2 (N=2): c3 has new d3 (score 100), while c2 only has d1 (count=1 -> score 25)
        List<CreateCorpus.Candidate> batch2 = corpus.selectCorpusWithStats(pool, 2).selected();
        assertEquals(2, batch2.size());
        assertEquals("line3", batch2.get(0).data().text());
        assertEquals("line2", batch2.get(1).data().text());
        assertTrue(pool.isEmpty());
    }

    @Test
    void repeatedFeatureInSingleSentenceIsCountedMultipleTimes() {
        SentenceData data = wordData("мама", "abab", "Rule1");
        Map<Feature, Integer> counts = FeatureExtractor.extractFeatureCounts(data);
        // "ab" appears twice in "abab": positions [0..2] and [2..4]
        assertEquals(2, counts.get(new Feature(FeatureType.DIPHONE, "ab")));
        assertEquals(1, counts.get(new Feature(FeatureType.DIPHONE, "ba")));
        assertEquals(1, counts.get(new Feature(FeatureType.PHONETIC_RULE, "Rule1")));

        CreateCorpus corpus = new CreateCorpus();
        CreateCorpus.Candidate c = corpus.createCandidate(data);
        assertEquals(2, c.featureCounts().get(new Feature(FeatureType.DIPHONE, "ab")));
    }

    @Test
    void lazyGreedyMatchesExactOrderAndTieBreaking() {
        CreateCorpus corpus = new CreateCorpus();

        Feature d1 = new Feature(FeatureType.DIPHONE, "d1");
        Feature d2 = new Feature(FeatureType.DIPHONE, "d2");
        Feature d3 = new Feature(FeatureType.DIPHONE, "d3");
        Feature d4 = new Feature(FeatureType.DIPHONE, "d4");

        // c0 and c1 tie initially (score 200 / 2 = 100), c0 must win by earlier index.
        // After c0 is selected (d1, d2 count -> 1), c1's score drops from 100 to 25,
        // so c2 (d3, score 100) and c3 (d4, score 100) must be chosen before c1.
        CreateCorpus.Candidate c0 = new CreateCorpus.Candidate(new SentenceData("s0"), 1, Set.of(d1, d2));
        CreateCorpus.Candidate c1 = new CreateCorpus.Candidate(new SentenceData("s1"), 1, Set.of(d1, d2));
        CreateCorpus.Candidate c2 = new CreateCorpus.Candidate(new SentenceData("s2"), 1, Set.of(d3));
        CreateCorpus.Candidate c3 = new CreateCorpus.Candidate(new SentenceData("s3"), 1, Set.of(d4));

        List<CreateCorpus.Candidate> pool = new ArrayList<>(List.of(c0, c1, c2, c3));
        CreateCorpus.SelectionResult result = corpus.selectCorpusWithStats(pool, 4);

        List<String> texts = result.selected().stream().map(c -> c.data().text()).toList();
        assertEquals(List.of("s0", "s2", "s3", "s1"), texts);
        assertEquals(100.0, result.firstScore(), 1e-6);
        assertEquals(25.0, result.lastScore(), 1e-6);
        assertTrue(pool.isEmpty());
    }
}
