package org.alex73.belvoice.ttscorpus.model;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;
import java.util.stream.Collectors;

public class SentenceData {
    public static final String TSV_HEADER = "GROUP\tTEXT\tTRANSCRIPTION\tDIGRAPHS\tTRIGRAPHS\tDIPHONES\tTRIPHONES\tPHONETIC_RULES";

    private String group;
    private final String text;
    private String transcription;
    private String digraphs;
    private String trigraphs;
    private String diphones;
    private String triphones;
    private String phoneticRules;

    public SentenceData(String text) {
        this.text = text;
    }

    public SentenceData(String group, String text, String transcription, String digraphs, String trigraphs, String diphones, String triphones, String phoneticRules) {
        this.group = group;
        this.text = text;
        this.transcription = transcription;
        this.digraphs = digraphs;
        this.trigraphs = trigraphs;
        this.diphones = diphones;
        this.triphones = triphones;
        this.phoneticRules = phoneticRules;
    }

    public String group() {
        return group;
    }

    public void setGroup(String group) {
        this.group = group;
    }

    public String text() {
        return text;
    }

    public String transcription() {
        return transcription;
    }

    public void setTranscription(String transcription) {
        this.transcription = transcription;
    }

    public String digraph() {
        return digraphs;
    }

    public void setDigraphs(String digraphs) {
        this.digraphs = digraphs;
    }

    public String trigraph() {
        return trigraphs;
    }

    public void setTrigraphs(String trigraphs) {
        this.trigraphs = trigraphs;
    }

    public String diphone() {
        return diphones;
    }

    public void setDiphones(String diphones) {
        this.diphones = diphones;
    }

    public String triphone() {
        return triphones;
    }

    public void setTriphones(String triphones) {
        this.triphones = triphones;
    }

    public String phoneticRule() {
        return phoneticRules;
    }

    public void setPhoneticRules(String phoneticRules) {
        this.phoneticRules = phoneticRules;
    }

    @Override
    public boolean equals(Object o) {
        if (o == null || getClass() != o.getClass()) return false;
        SentenceData wordData = (SentenceData) o;
        return Objects.equals(group, wordData.group)
                && Objects.equals(text, wordData.text)
                && Objects.equals(transcription, wordData.transcription)
                && Objects.equals(digraphs, wordData.digraphs)
                && Objects.equals(trigraphs, wordData.trigraphs)
                && Objects.equals(diphones, wordData.diphones)
                && Objects.equals(triphones, wordData.triphones)
                && Objects.equals(phoneticRules, wordData.phoneticRules);
    }

    @Override
    public int hashCode() {
        return Objects.hash(group, text, transcription, digraphs, trigraphs, diphones, triphones, phoneticRules);
    }

    @Override
    public String toString() {
        return "WordData[" +
                "group=" + group + ", " +
                "words=" + text + ", " +
                "transcription=" + transcription + ", " +
                "digraph=" + digraphs + ", " +
                "trigraph=" + trigraphs + ", " +
                "diphone=" + diphones + ", " +
                "triphone=" + triphones + ", " +
                "phoneticRule=" + phoneticRules + ']';
    }

    public String toTsvRow() {
        return String.join("\t",
                nonNull(group),
                nonNull(text),
                nonNull(transcription),
                nonNull(digraphs),
                nonNull(trigraphs),
                nonNull(diphones),
                nonNull(triphones),
                nonNull(phoneticRules));
    }

    public static void writeTsv(Path file, List<SentenceData> rows) throws IOException {
        try (BufferedWriter writer = Files.newBufferedWriter(file, StandardCharsets.UTF_8)) {
            writer.write(TSV_HEADER);
            writer.newLine();
            for (SentenceData data : rows) {
                writer.write(data.toTsvRow());
                writer.newLine();
            }
        }
    }

    public static void writeRow(BufferedWriter writer, SentenceData data) throws IOException {
        String line = data.toTsvRow();
        synchronized (writer) {
            writer.write(line);
            writer.newLine();
        }
    }

    /**
     * Мусіць чытацца ў той самай паслядоўнасці, у якой былі запісаныя радкі ў файл, бо парадак сказаў у корпусе мусіць быць захаваны.
     */
    public static List<SentenceData> readTsv(Path file) {
        try (BufferedReader reader = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            String headerLine = reader.readLine();
            if (headerLine == null) {
                return null;
            }
            TsvColumns cols = TsvColumns.parse(headerLine);
            if (cols.maxCol < 0) {
                return null;
            }
            return reader.lines().map(line -> {
                if (line.isEmpty()) {
                    return null;
                }
                return parseTsvLine(line, cols);
            }).collect(Collectors.toList());
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static SentenceData parseTsvLine(String line, TsvColumns cols) {
        String[] parts = line.split("\t", -1);
        return new SentenceData(
                col(parts, cols.groupIdx),
                col(parts, cols.wordsIdx),
                col(parts, cols.transcriptionIdx),
                col(parts, cols.digraphIdx),
                col(parts, cols.trigraphIdx),
                col(parts, cols.diphoneIdx),
                col(parts, cols.triphoneIdx),
                col(parts, cols.ruleIdx));
    }

    private static String col(String[] parts, int idx) {
        return !parts[idx].isEmpty() ? parts[idx] : null;
    }

    private static String nonNull(String value) {
        return value != null ? value : "";
    }

    private static final class TsvColumns {
        final int groupIdx;
        final int wordsIdx;
        final int transcriptionIdx;
        final int digraphIdx;
        final int trigraphIdx;
        final int diphoneIdx;
        final int triphoneIdx;
        final int ruleIdx;
        final int maxCol;

        private TsvColumns(int groupIdx, int wordsIdx, int transcriptionIdx, int digraphIdx,
                           int trigraphIdx, int diphoneIdx, int triphoneIdx, int ruleIdx) {
            this.groupIdx = groupIdx;
            this.wordsIdx = wordsIdx;
            this.transcriptionIdx = transcriptionIdx;
            this.digraphIdx = digraphIdx;
            this.trigraphIdx = trigraphIdx;
            this.diphoneIdx = diphoneIdx;
            this.triphoneIdx = triphoneIdx;
            this.ruleIdx = ruleIdx;
            this.maxCol = Math.max(groupIdx, Math.max(wordsIdx, Math.max(transcriptionIdx,
                    Math.max(digraphIdx, Math.max(trigraphIdx,
                            Math.max(diphoneIdx, Math.max(triphoneIdx, ruleIdx)))))));
        }

        static TsvColumns parse(String headerLine) {
            String[] headers = headerLine.split("\t", -1);
            int groupIdx = -1;
            int wordsIdx = -1;
            int transcriptionIdx = -1;
            int digraphIdx = -1;
            int trigraphIdx = -1;
            int diphoneIdx = -1;
            int triphoneIdx = -1;
            int ruleIdx = -1;

            for (int i = 0; i < headers.length; i++) {
                String h = headers[i].trim();
                if ("GROUP".equalsIgnoreCase(h)) {
                    groupIdx = i;
                } else if ("TEXT".equalsIgnoreCase(h)) {
                    wordsIdx = i;
                } else if ("TRANSCRIPTION".equalsIgnoreCase(h)) {
                    transcriptionIdx = i;
                } else if ("DIGRAPHS".equalsIgnoreCase(h)) {
                    digraphIdx = i;
                } else if ("TRIGRAPHS".equalsIgnoreCase(h)) {
                    trigraphIdx = i;
                } else if ("DIPHONES".equalsIgnoreCase(h)) {
                    diphoneIdx = i;
                } else if ("TRIPHONES".equalsIgnoreCase(h)) {
                    triphoneIdx = i;
                } else if ("PHONETIC_RULES".equalsIgnoreCase(h)) {
                    ruleIdx = i;
                }
            }
            return new TsvColumns(groupIdx, wordsIdx, transcriptionIdx, digraphIdx,
                    trigraphIdx, diphoneIdx, triphoneIdx, ruleIdx);
        }
    }
}
