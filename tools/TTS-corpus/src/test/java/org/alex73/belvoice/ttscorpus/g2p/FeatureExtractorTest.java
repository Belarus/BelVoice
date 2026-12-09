package org.alex73.belvoice.ttscorpus.g2p;

import org.alex73.belvoice.ttscorpus.tokens.TokenStr;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class FeatureExtractorTest {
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
}
