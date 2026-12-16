package org.alex73.belvoice.ttscorpus.g2p;

import org.alex73.belvoice.ttscorpus.model.G2PResult;
import org.alex73.belvoice.ttscorpus.model.SentenceData;
import org.alex73.belvoice.ttscorpus.tokens.TokenStr;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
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
        List<String> d = FeatureExtractor.phonemesWindows(tokens, 2);
        assertEquals(List.of("ˈab", "b ʋʲ", "ʋʲɣː"), d);

        List<String> tr = FeatureExtractor.phonemesWindows(tokens, 3);
        assertEquals(List.of("ˈab ʋʲ", "b ʋʲɣː"), tr);

        List<String> four = FeatureExtractor.phonemesWindows(tokens, 4);
        assertEquals(List.of("ˈab ʋʲɣː"), four);

        List<String> five = FeatureExtractor.phonemesWindows(tokens, 5);
        assertTrue(five.isEmpty());
    }

    @Test
    void tsvDoesNotStoreNgramsAndRecreatesThemOnRead(@TempDir Path tempDir) throws Exception {
        SentenceData original = new SentenceData("аб вг");
        original.setGroup("grp");
        FeatureExtractor.importFeaturesFromG2PResult(original, new G2PResult("аб вг", "ˈab ʋʲɣː", List.of("R1", "R2")));

        Path tsv = tempDir.resolve("test.tsv");
        SentenceData.writeTsv(tsv, List.of(original));

        List<String> lines = Files.readAllLines(tsv, StandardCharsets.UTF_8);
        assertEquals(2, lines.size());
        assertEquals("GROUP\tTEXT\tTRANSCRIPTION\tPHONETIC_RULES", lines.get(0));
        assertEquals("grp\tаб вг\tˈab ʋʲɣː\tR1;R2", lines.get(1));

        List<SentenceData> loaded = SentenceData.readTsv(tsv);
        assertEquals(1, loaded.size());
        SentenceData row = loaded.get(0);
        assertEquals("grp", row.group());
        assertEquals("аб вг", row.text());
        assertEquals("ˈab ʋʲɣː", row.transcription());
        assertEquals(List.of("аб", "б в", "вг"), FeatureExtractor.textWindows(row.text(), 2));
        assertEquals(List.of("аб в", "б вг"), FeatureExtractor.textWindows(row.text(), 3));
        byte[] rowTokens = TokenStr.str2tokens(row.transcription());
        assertEquals(List.of("ˈab", "b ʋʲ", "ʋʲɣː"), FeatureExtractor.phonemesWindows(rowTokens, 2));
        assertEquals(List.of("ˈab ʋʲ", "b ʋʲɣː"), FeatureExtractor.phonemesWindows(rowTokens, 3));
        assertEquals("R1;R2", row.phoneticRule());

        // Also verify legacy 8-column TSV files ignore stored n-grams and compute them from TEXT and TRANSCRIPTION
        Path legacyTsv = tempDir.resolve("legacy.tsv");
        Files.writeString(legacyTsv,
                "GROUP\tTEXT\tTRANSCRIPTION\tDIGRAPHS\tTRIGRAPHS\tDIPHONES\tTRIPHONES\tPHONETIC_RULES\n"
                        + "grp\tаб вг\tˈab ʋʲɣː\tstale\tstale\tstale\tstale\tR1\n",
                StandardCharsets.UTF_8);
        SentenceData.TsvColumns cols = SentenceData.readTsvHeader(legacyTsv);
        List<Long> offsets = new java.util.ArrayList<>();
        SentenceData.readTsv(legacyTsv, false, (offset, data) -> {
            offsets.add(offset);
            assertEquals(List.of("аб", "б в", "вг"), FeatureExtractor.textWindows(data.text(), 2));
            assertEquals(List.of("аб в", "б вг"), FeatureExtractor.textWindows(data.text(), 3));
            byte[] dataTokens = TokenStr.str2tokens(data.transcription());
            assertEquals(List.of("ˈab", "b ʋʲ", "ʋʲɣː"), FeatureExtractor.phonemesWindows(dataTokens, 2));
            assertEquals(List.of("ˈab ʋʲ", "b ʋʲɣː"), FeatureExtractor.phonemesWindows(dataTokens, 3));
            assertEquals("R1", data.phoneticRule());
        });
        assertEquals(1, offsets.size());
        try (RandomAccessFile raf = new RandomAccessFile(legacyTsv.toFile(), "r")) {
            SentenceData atOffset = SentenceData.readTsvLineAt(raf, cols, offsets.get(0));
            assertEquals(List.of("ˈab", "b ʋʲ", "ʋʲɣː"), FeatureExtractor.extractDiphones(atOffset.transcription()));
            assertEquals("R1", atOffset.phoneticRule());
        }

        SentenceData empty = new SentenceData("а");
        FeatureExtractor.importFeaturesFromG2PResult(empty, new G2PResult("а", "", List.of()));
        assertTrue(FeatureExtractor.extractFeatures(empty).isEmpty());
        assertNull(empty.phoneticRule());
    }
}
