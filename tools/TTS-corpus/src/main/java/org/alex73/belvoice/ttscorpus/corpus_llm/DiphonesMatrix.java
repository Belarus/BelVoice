package org.alex73.belvoice.ttscorpus.corpus_llm;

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
        for (String diphone : data.diphone().split(";")) {
            counts.computeIfAbsent(diphone, k -> new AtomicLong()).incrementAndGet();
        }
    }

    public void write(Path outputFile) throws IOException {
        writeMatrix(resolveSibling(outputFile, NORMAL_FILE), "");
        writeMatrix(resolveSibling(outputFile, BOUNDARY_FILE), " ");

        if (!counts.isEmpty()) {
            throw new RuntimeException("Counts map is not empty after writing matrices. Remaining entries: " + counts);
        }
    }

    private void writeMatrix(Path path, String diphonesSeparator) throws IOException {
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
                    AtomicLong value = counts.remove(row + diphonesSeparator + column);
                    writer.write("\t");
                    writer.write(value == null ? "" : value.toString());
                }
                writer.newLine();
            }
        }
    }

    private Path resolveSibling(Path outputFile, String fileName) {
        Path parent = outputFile.getParent();
        return parent != null ? parent.resolve(fileName) : Path.of(fileName);
    }
}
