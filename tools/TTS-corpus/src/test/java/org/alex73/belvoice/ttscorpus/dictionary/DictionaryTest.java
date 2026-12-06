package org.alex73.belvoice.ttscorpus.dictionary;

import org.alex73.belvoice.ttscorpus.model.Feature;
import org.alex73.belvoice.ttscorpus.model.FeatureType;
import org.alex73.belvoice.ttscorpus.model.WordData;
import org.alex73.belvoice.ttscorpus.tokens.TokenStr;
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
        G2PService.PhoneticResult r = new G2PService.PhoneticResult("ˈab ʋʲɣː", List.of("R: x"));
        WordData data = new WordData("аб вг");
        FeatureExtractor.fillFeatures(data, r);
        assertEquals("аб;б в;вг", data.digraph());
        assertEquals("аб в;б вг", data.trigraph());
        assertEquals("ˈab;b ʋʲ;ʋʲɣː", data.diphone());
        assertEquals("ˈab ʋʲ;b ʋʲɣː", data.triphone());
        assertEquals("R: x", data.phoneticRule());
    }

    @Test
    void textWindows() {
        List<String> d = FeatureExtractor.textWindows("рака аблокі", 2);
        assertEquals(List.of("ра", "ак", "ка", "а а", "аб", "бл", "ло", "ок", "кі"), d);

        List<String> tr = FeatureExtractor.textWindows("рака аблокі", 3);
        assertEquals(List.of("рак", "ака", "ка а", "а аб", "абл", "бло", "лок", "окі"), tr);
    }

    @Test
    void textWindowsWithStressMark() {
        List<String> d = FeatureExtractor.textWindows("до\u0301ждж спрэ\u0301чка", 2);
        assertEquals(List.of("до\u0301", "о\u0301ж", "жд", "дж", "ж с", "сп", "пр", "рэ\u0301", "э\u0301ч", "чк", "ка"), d);

        List<String> tr = FeatureExtractor.textWindows("до\u0301ждж спрэ\u0301чка", 3);
        assertEquals(List.of("до\u0301ж", "о\u0301жд", "ждж", "дж с", "ж сп", "спр", "прэ\u0301", "рэ\u0301ч", "э\u0301чк", "чка"), tr);
    }

    @Test
    void windowsWithSpaces() {
        byte[] tokens = TokenStr.str2tokens("ˈab ʋʲɣː");
        List<String> d = FeatureExtractor.windows(tokens, 2);
        assertEquals(List.of("ˈab", "b ʋʲ", "ʋʲɣː"), d);

        List<String> tr = FeatureExtractor.windows(tokens, 3);
        assertEquals(List.of("ˈab ʋʲ", "b ʋʲɣː"), tr);

        List<String> four = FeatureExtractor.windows(tokens, 4);
        assertEquals(List.of("ˈab ʋʲɣː"), four);

        List<String> five = FeatureExtractor.windows(tokens, 5);
        assertTrue(five.isEmpty());
    }

    @Test
    void loadFromTsv(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("dictionary.tsv");
        String content = DictionaryBuilder.HEADER + "\n"
                + "\tаб\t\tаб\t\ta-b;b-c\t\t\n"
                + "g1\tаб ба\t\t\tабв\tb|b\t\t\n";
        java.nio.file.Files.writeString(file, content);

        Dictionary l = DictionaryStore.load(file);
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
}
