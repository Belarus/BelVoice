package org.alex73.belvoice.ttscorpus.corpus_llm;

import org.alex73.belvoice.ttscorpus.g2p.FeatureExtractor;
import org.alex73.belvoice.ttscorpus.g2p.G2PDirect;
import org.alex73.belvoice.ttscorpus.model.Feature;
import org.alex73.belvoice.ttscorpus.model.FeatureType;
import org.alex73.belvoice.ttscorpus.model.G2PResult;
import org.alex73.belvoice.ttscorpus.model.SentenceData;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

class DictionaryTest {
    @Test
    void headTail() {
        assertEquals("спрэ", BoundaryClustering.head("спрэчка", false));
        assertEquals("спрэ\u0301", BoundaryClustering.head("спрэ\u0301чка", false));
        assertEquals("ождж", BoundaryClustering.tail("дождж", false));
        assertEquals("о\u0301ждж", BoundaryClustering.tail("до\u0301ждж", false));
        assertEquals("ўў", BoundaryClustering.head("ўў", false));
        assertEquals("ст", BoundaryClustering.tail("ст", false));

        assertEquals("спр", BoundaryClustering.head("спрэчка", true));
        assertEquals("спр", BoundaryClustering.head("спрэ\u0301чка", true));
        assertEquals("", BoundaryClustering.head("аблокі", true));
        assertEquals("ждж", BoundaryClustering.tail("дождж", true));
        assertEquals("ждж", BoundaryClustering.tail("до\u0301ждж", true));
        assertEquals("", BoundaryClustering.tail("рака", true));
    }

    @Test
    void normalize() {
        assertEquals("Аага\u0301мны", GrammarWordLoader.normalize("Аага\u0301мны"));
        assertNull(GrammarWordLoader.normalize(""));
        assertNull(GrammarWordLoader.normalize(null));
    }

    @Test
    void features() {
        G2PResult r = new G2PResult("", "ˈab ʋʲɣː", List.of("R: x"));
        SentenceData data = new SentenceData("аб вг");
        FeatureExtractor.fillFeatures(data, r);
        assertEquals("аб;б в;вг", data.digraph());
        assertEquals("аб в;б вг", data.trigraph());
        assertEquals("ˈab;b ʋʲ;ʋʲɣː", data.diphone());
        assertEquals("ˈab ʋʲ;b ʋʲɣː", data.triphone());
        assertEquals("R: x", data.phoneticRule());
    }

    @Test
    void loadFromTsv(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("dictionary.tsv");
        String content = DictionaryBuilder.HEADER + "\n"
                + "\tаб\t\tаб\t\ta-b;b-c\t\t\n"
                + "g1\tаб ба\t\t\tабв\tb|b\t\t\n";
        java.nio.file.Files.writeString(file, content);

        Dictionary l = new Dictionary(file);
        assertEquals(List.of("аб"), l.getWordsByFeature(FeatureType.DIPHONE, "a-b"));
        assertEquals(List.of("аб"), l.getWordsByFeature(FeatureType.DIPHONE, "b-c"));
        assertEquals(List.of("аб ба"), l.getWordsByFeature(FeatureType.DIPHONE, "b|b"));
        assertEquals(List.of("аб"), l.getWordsByFeature(FeatureType.DIGRAPH, "аб"));
        assertEquals(List.of("аб ба"), l.getWordsByFeature(FeatureType.TRIGRAPH, "абв"));
        assertEquals(List.of("аб"), l.getWordsByFeature(new Feature(FeatureType.DIPHONE, "a-b")));
    }

    @Test
    void boundaryClusteringLetters() {
        assertEquals("ждж спр", BoundaryClustering.letterBoundary("дождж", "спрэчка"));
        assertEquals("ждж спр", BoundaryClustering.letterBoundary("до\u0301ждж", "спрэ\u0301чка"));
        assertEquals(" ", BoundaryClustering.letterBoundary("рака", "аблокі"));
        assertEquals(" спр", BoundaryClustering.letterBoundary("рака", "спрэчка"));
        assertEquals("ждж ", BoundaryClustering.letterBoundary("дождж", "аблокі"));
        assertEquals("з л", BoundaryClustering.letterBoundary("з", "лесу"));
        assertEquals("л з", BoundaryClustering.letterBoundary("стол", "з"));
    }

    @Test
    void boundaryClusteringTokens() {
        assertEquals("bː ʋʲɣː", BoundaryClustering.tokenBoundary("ˈabː ʋʲɣː"));
        assertEquals("bː ʋʲɣː", BoundaryClustering.tokenBoundary("ˈabː ˈʋʲɣːa"));
        assertEquals(" ", BoundaryClustering.tokenBoundary("ka ˈab"));
    }

    @Test
    void buildDictionaryWithG2PDirect(@TempDir Path dir) throws Exception {
        Path outputFile = dir.resolve("dictionary.tsv");
        DictionaryBuilder builder = new DictionaryBuilder(new G2PDirect(), 40, 0);
        builder.build(List.of("рака\u0301", "до\u0301ждж"), outputFile);

        assertTrue(java.nio.file.Files.exists(outputFile));
        assertTrue(java.nio.file.Files.exists(dir.resolve("clusters_letters.tsv")));
        assertTrue(java.nio.file.Files.exists(dir.resolve("clusters_tokens.tsv")));

        Dictionary dict = new Dictionary(outputFile);
        assertFalse(dict.invertedIndex.get(FeatureType.DIPHONE).isEmpty());
        assertFalse(dict.invertedIndex.get(FeatureType.TRIPHONE).isEmpty());
        List<String> lines = java.nio.file.Files.readAllLines(outputFile);
        // Header + 2 single words + 4 pairs (2x2)
        assertEquals(7, lines.size());
    }
}
