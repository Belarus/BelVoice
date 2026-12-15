package org.alex73.belvoice.ttscorpus.statistics;

import org.alex73.belvoice.ttscorpus.model.SentenceData;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DiphonesMatrixTest {

    @Test
    void writesCorpusMatricesWithoutDictionary(@TempDir Path tempDir) throws Exception {
        Path corpusFile = tempDir.resolve("corpus.tsv");
        SentenceData.writeTsv(corpusFile, List.of(
                new SentenceData("g1", "бам", "b a m", null, null, "ba;am", null, null),
                new SentenceData("g1", "ба ба", "b a b a", null, null, "ba;a b;ba", null, null)
        ));

        DiphonesMatrix.main(new String[]{corpusFile.toString()});

        Path normalFile = tempDir.resolve(DiphonesMatrix.NORMAL_FILE);
        Path boundaryFile = tempDir.resolve(DiphonesMatrix.BOUNDARY_FILE);
        assertTrue(Files.exists(normalFile));
        assertTrue(Files.exists(boundaryFile));

        assertEquals("3", readCell(normalFile, "b", "a"));
        assertEquals("1", readCell(normalFile, "a", "m"));
        assertEquals("", readCell(normalFile, "m", "a"));

        assertEquals("1", readCell(boundaryFile, "a", "b"));
        assertEquals("", readCell(boundaryFile, "b", "a"));
    }

    @Test
    void writesNegativeDictionaryCountsForMissingDiphones(@TempDir Path tempDir) throws Exception {
        Path corpusFile = tempDir.resolve("corpus.tsv");
        SentenceData.writeTsv(corpusFile, List.of(
                new SentenceData("g1", "бам", "b a m", null, null, "ba;am;a b", null, null),
                new SentenceData("g1", "ба", "b a", null, null, "ba", null, null)
        ));

        Path dictFile = tempDir.resolve("dictionary.tsv");
        SentenceData.writeTsv(dictFile, List.of(
                new SentenceData(null, "ба", "b a", null, null, "ba", null, null),
                new SentenceData(null, "мама", "m a m a", null, null, "ma;am;ma", null, null),
                new SentenceData("g1", "ба ба", "b a b a", null, null, "ba;a b;ba;b a", null, null)
        ));

        DiphonesMatrix.main(new String[]{corpusFile.toString(), dictFile.toString()});

        Path normalFile = tempDir.resolve(DiphonesMatrix.NORMAL_FILE);
        Path boundaryFile = tempDir.resolve(DiphonesMatrix.BOUNDARY_FILE);

        assertEquals("2", readCell(normalFile, "b", "a"));
        assertEquals("1", readCell(normalFile, "a", "m"));
        assertEquals("-2", readCell(normalFile, "m", "a"));
        assertEquals("", readCell(normalFile, "a", "b"));

        assertEquals("1", readCell(boundaryFile, "a", "b"));
        assertEquals("-1", readCell(boundaryFile, "b", "a"));
        assertEquals("", readCell(boundaryFile, "m", "a"));

        DiphonesMatrix corpusMatrix = DiphonesMatrix.collectFromFile(corpusFile);
        DiphonesMatrix dictMatrix = DiphonesMatrix.collectFromFile(dictFile);
        DiphonesMatrix.MatrixStats stats = corpusMatrix.write(corpusFile, dictMatrix);
        assertEquals(3, stats.corpusDiphones());
        assertEquals(2, stats.dictionaryOnlyDiphones());
    }

    private static String readCell(Path matrixFile, String rowToken, String colToken) throws Exception {
        List<String> lines = Files.readAllLines(matrixFile, StandardCharsets.UTF_8);
        String[] headers = lines.get(0).split("\t", -1);
        int colIdx = -1;
        for (int i = 1; i < headers.length; i++) {
            if (colToken.equals(headers[i])) {
                colIdx = i;
                break;
            }
        }
        assertTrue(colIdx >= 1, "Column not found: " + colToken);

        for (int r = 1; r < lines.size(); r++) {
            String[] parts = lines.get(r).split("\t", -1);
            if (rowToken.equals(parts[0])) {
                return parts[colIdx];
            }
        }
        throw new AssertionError("Row not found: " + rowToken);
    }
}
