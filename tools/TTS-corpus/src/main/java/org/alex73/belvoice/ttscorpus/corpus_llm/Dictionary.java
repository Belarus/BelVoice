package org.alex73.belvoice.ttscorpus.corpus_llm;

import org.alex73.belvoice.ttscorpus.model.SentenceData;

import java.io.IOException;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Inverted index feature -> words / "word1 word2" keys.
 */
public class Dictionary {
    public final Map<String, List<String>> diphoneWords = new ConcurrentHashMap<>();
    public final Map<String, List<String>> diphoneGroups = new ConcurrentHashMap<>();

    public Dictionary(Path file) throws IOException {
        System.out.print("Чытаем слоўнік з файла " + file + " ... ");
        Map<String, Set<String>> wordSets = new ConcurrentHashMap<>();
        Map<String, Set<String>> groupSets = new ConcurrentHashMap<>();
        SentenceData.readTsv(file, true, data -> indexDiphones(data, wordSets, groupSets));
        for (Map.Entry<String, Set<String>> e : wordSets.entrySet()) {
            diphoneWords.put(e.getKey(), List.copyOf(e.getValue()));
        }
        for (Map.Entry<String, Set<String>> e : groupSets.entrySet()) {
            diphoneGroups.put(e.getKey(), List.copyOf(e.getValue()));
        }
        System.out.println("OK");
    }

    private static void indexDiphones(SentenceData data, Map<String, Set<String>> wordSets,
                                      Map<String, Set<String>> groupSets) {
        String diphones = data.diphone();
        if (diphones == null || diphones.isEmpty()) {
            return;
        }
        boolean hasGroup = data.group() != null && !data.group().isEmpty();
        boolean isSingleWord = !hasGroup && data.text() != null && data.text().indexOf(' ') < 0;
        String word = isSingleWord ? data.text().intern() : null;
        String group = hasGroup ? data.group().intern() : null;

        int len = diphones.length();
        int start = 0;
        for (int i = 0; i <= len; i++) {
            if (i == len || diphones.charAt(i) == ';') {
                if (i > start) {
                    String val = diphones.substring(start, i).intern();
                    if (val.indexOf(' ') >= 0) {
                        if (group != null) {
                            groupSets.computeIfAbsent(val, k -> ConcurrentHashMap.newKeySet()).add(group);
                        }
                    } else if (word != null) {
                        wordSets.computeIfAbsent(val, k -> ConcurrentHashMap.newKeySet()).add(word);
                    }
                }
                start = i + 1;
            }
        }
    }

    public List<String> getSingleWordsByDiphone(String diphone) {
        List<String> list = diphoneWords.get(diphone);
        return list != null ? list : Collections.emptyList();
    }

    public List<String> getGroupsByDiphone(String diphone) {
        List<String> list = diphoneGroups.get(diphone);
        return list != null ? list : Collections.emptyList();
    }
}
