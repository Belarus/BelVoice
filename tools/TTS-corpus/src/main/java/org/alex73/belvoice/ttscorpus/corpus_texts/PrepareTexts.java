package org.alex73.belvoice.ttscorpus.corpus_texts;

import org.alex73.belvoice.ttscorpus.g2p.FeatureExtractor;
import org.alex73.belvoice.ttscorpus.g2p.G2PBelVoiceClient;
import org.alex73.belvoice.ttscorpus.model.G2PResult;
import org.alex73.belvoice.ttscorpus.model.SentenceData;

import java.io.BufferedWriter;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.List;
import java.util.Objects;
import java.util.stream.Stream;

/**
 * Падрыхтоўчы этап модуля 1: папярэдняя фанетычная і графемная апрацоўка гатовых тэкстаў.
 * <p>
 * Рэкурсіўна чытае тэкставыя файлы з каталога {@code inputDir}, для кожнага радка выконвае
 * нармалізацыю і транскрыпцыю праз BelVoice ({@link G2PBelVoiceClient}), вылучае метрыкі разнастайнасці
 * ({@link FeatureExtractor}) і запісвае побач файл у фармаце {@code .tsv}.
 */
public class PrepareTexts {
    private final G2PBelVoiceClient g2p;

    private BufferedWriter errors;

    public PrepareTexts(G2PBelVoiceClient g2p) {
        this.g2p = Objects.requireNonNull(g2p, "g2p");
    }

    /**
     * Рэкурсіўна апрацоўвае ўсе тэкставыя файлы ў каталогу {@code inputDir}.
     */
    public void prepareDirectory(Path inputDir) throws IOException {
        List<Path> files;
        try (Stream<Path> walk = Files.walk(inputDir)) {
            files = walk
                    .filter(Files::isRegularFile)
                    .filter(p -> {
                        String name = p.getFileName().toString().toLowerCase();
                        return !name.endsWith(".tsv") && !name.endsWith(".tsv.new") && !name.equals("errors.txt");
                    })
                    .sorted()
                    .toList();
        }
        errors = Files.newBufferedWriter(inputDir.resolve("errors.txt"), StandardCharsets.UTF_8);
        try {
            files.parallelStream().forEach(file -> {
                try {
                    Path tsvFile = prepareFile(file);
                    System.out.println("Апрацаваны файл: " + file + " -> " + tsvFile);
                } catch (IOException e) {
                    throw new UncheckedIOException(e);
                }
            });
        } catch (UncheckedIOException e) {
            throw e.getCause();
        } finally {
            errors.close();
        }
    }

    /**
     * Апрацоўвае адзін тэкставы файл у памяці, запісвае ў часовы файл {@code .tsv.new}
     * і потым пераназывае яго ў {@code .tsv}. Калі {@code .tsv} ужо існуе, файл прапускаецца.
     */
    public Path prepareFile(Path inputFile) throws IOException {
        Path outputFile = tsvPathFor(inputFile);
        if (Files.exists(outputFile)) {
            return outputFile;
        }

        List<String> rawLines = Files.readAllLines(inputFile, StandardCharsets.UTF_8);
        List<SentenceData> rows = rawLines.stream()
                .map(PrepareTexts::cleanLine)
                .filter(line -> !line.isEmpty())
                .map(this::processLine)
                .filter(Objects::nonNull)
                .toList();

        Path tempFile = outputFile.resolveSibling(outputFile.getFileName() + ".new");
        SentenceData.writeTsv(tempFile, rows);
        Files.move(tempFile, outputFile, StandardCopyOption.REPLACE_EXISTING);
        return outputFile;
    }

    private SentenceData processLine(String line) {
        try {
            G2PResult result = g2p.transcribe(line);
            String normalizedText = (result.normalizedText() != null && !result.normalizedText().isEmpty())
                    ? result.normalizedText()
                    : line;
            SentenceData data = new SentenceData(normalizedText);
            FeatureExtractor.fillFeatures(data, result);
            return data;
        } catch (Exception e) {
            synchronized (errors) {
                try {
                    errors.write(e.getMessage() + ": " + line + "\n");
                } catch (IOException ex) {
                    throw new UncheckedIOException(ex);
                }
            }
            return null;
        }
    }

    static String cleanLine(String line) {
        if (line == null) {
            return "";
        }
        line = line.replaceAll("##.*", "").replaceAll("<[^>]+>", "");
        line = line.replace("&lt;", "<").replace("&gt;", ">");
        return line.trim();
    }

    static Path tsvPathFor(Path inputFile) {
        String fileName = inputFile.getFileName().toString();
        String tsvName = fileName.toLowerCase().endsWith(".txt")
                ? fileName.substring(0, fileName.length() - 4) + ".tsv"
                : fileName + ".tsv";
        Path parent = inputFile.getParent();
        return parent != null ? parent.resolve(tsvName) : Path.of(tsvName);
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 1) {
            System.err.println("Usage: PrepareTexts <input-texts-dir>");
            System.exit(1);
        }
        Path inputDir = Path.of(args[0]);
        new PrepareTexts(new G2PBelVoiceClient()).prepareDirectory(inputDir);
    }
}
