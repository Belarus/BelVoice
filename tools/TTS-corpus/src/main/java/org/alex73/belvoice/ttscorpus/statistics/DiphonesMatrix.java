package org.alex73.belvoice.ttscorpus.statistics;

import org.alex73.belvoice.ttscorpus.model.SentenceData;
import org.alex73.belvoice.ttscorpus.tokens.TokenStr;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Збірае колькасці спалучэнняў суседніх дыфонаў і запісвае дзве матрыцы ў TSV.
 */
public final class DiphonesMatrix {
    public static final String NORMAL_FILE = "diphone_combinations.tsv";
    public static final String BOUNDARY_FILE = "diphone_boundary_combinations.tsv";
    public static final String TSV_HEADER = "DIPHONE";

    private final Map<String, AtomicLong> counts = new ConcurrentHashMap<>();

    public void clear() {
        counts.clear();
    }

    public void collect(SentenceData data) {
        if (data == null || data.diphone() == null || data.diphone().isEmpty()) {
            return;
        }
        String diphones = data.diphone();
        int len = diphones.length();
        int start = 0;
        for (int i = 0; i <= len; i++) {
            if (i == len || diphones.charAt(i) == ';') {
                if (i > start) {
                    String diphone = diphones.substring(start, i);
                    AtomicLong counter = counts.get(diphone);
                    if (counter == null) {
                        counter = counts.computeIfAbsent(diphone, k -> new AtomicLong());
                    }
                    counter.incrementAndGet();
                }
                start = i + 1;
            }
        }
    }

    public static DiphonesMatrix collectFromFile(Path tsvFile) throws IOException {
        DiphonesMatrix matrix = new DiphonesMatrix();
        SentenceData.readTsv(tsvFile, true, matrix::collect);
        return matrix;
    }

    public record MatrixStats(int corpusDiphones, int dictionaryOnlyDiphones) {
    }

    public void write(Path outputFile) throws IOException {
        write(outputFile, null);
    }

    public MatrixStats write(Path outputFile, DiphonesMatrix dictionaryMatrix) throws IOException {
        MatrixStats stats = writeMatrices(outputFile, dictionaryMatrix);
        checkRemainingEntries(dictionaryMatrix);
        return stats;
    }

    private MatrixStats writeMatrices(Path outputFile, DiphonesMatrix dictionaryMatrix) throws IOException {
        Map<String, AtomicLong> dictCounts = dictionaryMatrix != null ? dictionaryMatrix.counts : null;
        int[] stats = new int[2];
        writeMatrix(resolveSibling(outputFile, NORMAL_FILE), "", dictCounts, stats);
        writeMatrix(resolveSibling(outputFile, BOUNDARY_FILE), " ", dictCounts, stats);
        return new MatrixStats(stats[0], stats[1]);
    }

    private void checkRemainingEntries(DiphonesMatrix dictionaryMatrix) {
        if (!counts.isEmpty()) {
            throw new RuntimeException("Counts map is not empty after writing matrices. Remaining entries: " + counts);
        }
        if (dictionaryMatrix != null && !dictionaryMatrix.counts.isEmpty()) {
            throw new RuntimeException("Dictionary counts map is not empty after writing matrices. Remaining entries: " + dictionaryMatrix.counts);
        }
    }

    private void writeMatrix(Path path, String diphonesSeparator, Map<String, AtomicLong> dictCounts, int[] stats) throws IOException {
        try (BufferedWriter writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            writer.write(TSV_HEADER);
            for (String column : TokenStr.token2str) {
                writer.write("\t");
                writer.write(column);
            }
            writer.newLine();

            for (String row : TokenStr.token2str) {
                writer.write(row);
                for (String column : TokenStr.token2str) {
                    String key = row + diphonesSeparator + column;
                    AtomicLong value = counts.remove(key);
                    AtomicLong dictValue = dictCounts != null ? dictCounts.remove(key) : null;
                    writer.write("\t");
                    if (value != null) {
                        writer.write(value.toString());
                        stats[0]++;
                    } else if (dictValue != null) {
                        writer.write("-");
                        writer.write(dictValue.toString());
                        stats[1]++;
                    }
                }
                writer.newLine();
            }
        }
    }

    private Path resolveSibling(Path outputFile, String fileName) {
        Path parent = outputFile.getParent();
        return parent != null ? parent.resolve(fileName) : Path.of(fileName);
    }

    public static void generate(Path corpusFile, Path dictionaryFile) throws IOException {
        DiphonesMatrix corpusMatrix = collectFromFile(corpusFile);
        DiphonesMatrix dictionaryMatrix = dictionaryFile != null ? collectFromFile(dictionaryFile) : null;
        MatrixStats stats = corpusMatrix.writeMatrices(corpusFile, dictionaryMatrix);
        if (dictionaryFile != null) {
            System.out.println("Знойдзена дыфонаў у корпусе: " + stats.corpusDiphones()
                    + ", толькі ў dictionary.tsv: " + stats.dictionaryOnlyDiphones());
        } else {
            System.out.println("Знойдзена дыфонаў у корпусе: " + stats.corpusDiphones());
        }
        corpusMatrix.checkRemainingEntries(dictionaryMatrix);
    }

    public static void main(String[] args) throws IOException {
        if (args.length < 1 || args.length > 2) {
            System.err.println("Usage: DiphonesMatrix <corpus.tsv> [dictionary.tsv]");
            System.exit(1);
        }
        Path corpusFile = Path.of(args[0]);
        Path dictionaryFile = args.length == 2 ? Path.of(args[1]) : null;
        generate(corpusFile, dictionaryFile);
    }
}
