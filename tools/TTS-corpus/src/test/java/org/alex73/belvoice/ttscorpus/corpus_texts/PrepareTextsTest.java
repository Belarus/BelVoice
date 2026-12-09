package org.alex73.belvoice.ttscorpus.corpus_texts;

import org.alex73.belvoice.ttscorpus.g2p.G2PBelVoiceClient;
import org.alex73.belvoice.ttscorpus.model.G2PResult;
import org.alex73.belvoice.ttscorpus.model.SentenceData;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class PrepareTextsTest {

    static class MockG2PService extends G2PBelVoiceClient {
        private final Map<String, G2PResult> responses = new HashMap<>();
        private final List<String> calls = Collections.synchronizedList(new ArrayList<>());

        public void mock(String input, String normalized, String transcription, List<String> rules) {
            responses.put(input, new G2PResult(normalized, transcription, rules));
        }

        public List<String> getCalls() {
            return calls;
        }

        @Override
        public G2PResult transcribe(String text) {
            calls.add(text);
            G2PResult r = responses.get(text);
            if (r == null) {
                throw new RuntimeException("Unknown text: " + text);
            }
            return r;
        }
    }

    @Test
    void prepareDirectoryWritesTsvAndSkipsExistingTsv(@TempDir Path dir) throws Exception {
        Path subDir = dir.resolve("sub");
        Files.createDirectories(subDir);

        Path f1 = dir.resolve("text1.txt");
        Files.writeString(f1, "## comment\n<tag>Прывітанне\n\nПамылковы радок\n");

        Path f2 = subDir.resolve("notes");
        Files.writeString(f2, "Дзень добры\n");

        Path existingTsv = dir.resolve("ignore.tsv");
        Files.writeString(existingTsv, "old\n");

        MockG2PService g2p = new MockG2PService();
        g2p.mock("Прывітанне", "прывіта\u0301нне", "ˈab ʋʲɣː", List.of("R1"));
        g2p.mock("Дзень добры", "дзень до\u0301бры", "ˈabː ʋʲɣː", List.of("R2", "R1"));

        PrepareTexts prepareTexts = new PrepareTexts(g2p);
        prepareTexts.prepareDirectory(dir);

        Path tsv1 = dir.resolve("text1.tsv");
        Path tsv2 = subDir.resolve("notes.tsv");
        assertTrue(Files.exists(tsv1));
        assertTrue(Files.exists(tsv2));
        assertEquals("old\n", Files.readString(existingTsv));

        List<String> lines1 = Files.readAllLines(tsv1);
        assertEquals(2, lines1.size());
        assertEquals(SentenceData.TSV_HEADER, lines1.get(0));
        String[] cols1 = lines1.get(1).split("\t", -1);
        assertEquals(8, cols1.length);
        assertEquals("", cols1[0]);
        assertEquals("прывіта\u0301нне", cols1[1]);
        assertEquals("ˈab ʋʲɣː", cols1[2]);
        assertFalse(cols1[3].isEmpty()); // DIGRAPH
        assertFalse(cols1[4].isEmpty()); // TRIGRAPH
        assertFalse(cols1[5].isEmpty()); // DIPHONE
        assertFalse(cols1[6].isEmpty()); // TRIPHONE
        assertEquals("R1", cols1[7]);

        List<String> lines2 = Files.readAllLines(tsv2);
        assertEquals(2, lines2.size());
        String[] cols2 = lines2.get(1).split("\t", -1);
        assertEquals("дзень до\u0301бры", cols2[1]);
        assertEquals("R2;R1", cols2[7]);
    }

    @Test
    void prepareFileSkipsWhenTsvAlreadyExists(@TempDir Path dir) throws Exception {
        Path inputFile = dir.resolve("book.txt");
        Files.writeString(inputFile, "## header comment\nПершы радок\nДругі радок\n");

        Path tsvFile = dir.resolve("book.tsv");
        String existingContent = SentenceData.TSV_HEADER + "\n"
                + "пе\u0301ршы радок\tˈab\tаб\tабв\ta-b\ta-b-v\tR1\n";
        Files.writeString(tsvFile, existingContent);

        MockG2PService g2p = new MockG2PService();
        new PrepareTexts(g2p).prepareFile(inputFile);

        assertTrue(g2p.getCalls().isEmpty());
        assertEquals(existingContent, Files.readString(tsvFile));
        assertFalse(Files.exists(dir.resolve("book.tsv.new")));
    }

    @Test
    void prepareFileProcessesLinesSequentiallyAndLeavesNoTempFile(@TempDir Path dir) throws Exception {
        Path inputFile = dir.resolve("many.txt");
        StringBuilder sb = new StringBuilder();
        MockG2PService g2p = new MockG2PService();
        List<String> expectedOrder = new ArrayList<>();
        for (int i = 1; i <= 105; i++) {
            String line = "Радок " + i;
            sb.append(line).append('\n');
            expectedOrder.add(line);
            g2p.mock(line, "радо\u0301к " + i, "ˈab ʋʲɣː", List.of("R1"));
        }
        Files.writeString(inputFile, sb.toString());

        Path tsvFile = new PrepareTexts(g2p).prepareFile(inputFile);

        assertEquals(expectedOrder, g2p.getCalls());
        assertFalse(Files.exists(dir.resolve("many.tsv.new")));
        List<String> tsvLines = Files.readAllLines(tsvFile);
        assertEquals(106, tsvLines.size());
        assertEquals(SentenceData.TSV_HEADER, tsvLines.get(0));
    }
}
