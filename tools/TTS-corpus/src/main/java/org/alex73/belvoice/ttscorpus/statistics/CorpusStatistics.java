package org.alex73.belvoice.ttscorpus.statistics;

import org.alex73.belvoice.ttscorpus.corpus_texts.CreateCorpusFromTexts;
import org.alex73.belvoice.ttscorpus.model.Feature;
import org.alex73.belvoice.ttscorpus.model.FeatureRegistry;
import org.alex73.belvoice.ttscorpus.model.FeatureType;
import org.alex73.belvoice.ttscorpus.model.SentenceData;

import java.util.*;

/**
 * Вылічэнне і вывад статыстыкі па корпусе TTS.
 */
public final class CorpusStatistics {
    private CorpusStatistics() {
    }

    public static Map<FeatureType, Set<Feature>> collectAvailableFeatures(
            Collection<CreateCorpusFromTexts.Candidate> initialCandidates,
            Collection<CreateCorpusFromTexts.Candidate> rawCandidates,
            FeatureRegistry registry) {
        Map<FeatureType, Set<Feature>> available = new EnumMap<>(FeatureType.class);
        for (CreateCorpusFromTexts.Candidate c : initialCandidates) {
            for (int id : c.featureIds()) {
                Feature f = registry.getFeature(id);
                available.computeIfAbsent(f.type(), k -> new HashSet<>()).add(f);
            }
        }
        for (CreateCorpusFromTexts.Candidate c : rawCandidates) {
            for (int id : c.featureIds()) {
                Feature f = registry.getFeature(id);
                available.computeIfAbsent(f.type(), k -> new HashSet<>()).add(f);
            }
        }
        return available;
    }

    public static void printCorpusStats(String label,
                                        List<SentenceData> sentences,
                                        int[] wordLengths,
                                        Map<Feature, Integer> featureCounts) {
        System.out.println("=== Статыстыка корпуса (" + label + ") ===");
        if (sentences.isEmpty()) {
            System.out.println("Корпус пусты (0 радкоў).");
            System.out.println("======================");
            return;
        }

        int totalWords = 0;
        int[] sortedWordLengths = Arrays.copyOf(wordLengths, wordLengths.length);
        int[] charLengths = new int[sentences.size()];
        for (int i = 0; i < sentences.size(); i++) {
            int w = sortedWordLengths[i];
            charLengths[i] = sentences.get(i).text().length();
            totalWords += w;
        }
        Arrays.sort(sortedWordLengths);
        Arrays.sort(charLengths);

        System.out.printf(Locale.US, "Усяго ў корпусе: %d сказаў, %d слоў%n", sentences.size(), totalWords);
        System.out.printf(Locale.US, "Даўжыня сказа (у словах): ад %d да %d (палова сказаў <= %.1f, у сярэднім %.2f)%n",
                sortedWordLengths[0], sortedWordLengths[sortedWordLengths.length - 1],
                median(sortedWordLengths), (double) totalWords / sentences.size());
        System.out.printf(Locale.US, "Даўжыня сказа (у сімвалах): ад %d да %d (палова сказаў <= %.1f)%n",
                charLengths[0], charLengths[charLengths.length - 1], median(charLengths));

        System.out.println("Фанетычнае пакрыццё (колькі разоў кожная прыкмета сустракаецца ў корпусе):");
        List<FeatureType> reportedTypes = List.of(FeatureType.DIPHONE, FeatureType.TRIPHONE, FeatureType.PHONETIC_RULE);
        for (FeatureType type : reportedTypes) {
            List<Integer> counts = new ArrayList<>();
            int count1 = 0;
            int count2to4 = 0;
            int count5plus = 0;
            for (Map.Entry<Feature, Integer> entry : featureCounts.entrySet()) {
                if (entry.getKey().type() == type) {
                    int cnt = entry.getValue();
                    counts.add(cnt);
                    if (cnt == 1) {
                        count1++;
                    } else if (cnt <= 4) {
                        count2to4++;
                    } else {
                        count5plus++;
                    }
                }
            }
            if (counts.isEmpty()) {
                continue;
            }
            Collections.sort(counts);
            String typeName = switch (type) {
                case DIPHONE -> "Дыфоны (пары суседніх гукаў)";
                case TRIPHONE -> "Трыфоны (тройкі суседніх гукаў)";
                case PHONETIC_RULE -> "Фанетычныя правілы";
                default -> type.name();
            };
            if (!counts.isEmpty()) {
                int[] arr = counts.stream().mapToInt(Integer::intValue).toArray();
                double mean = Arrays.stream(arr).average().orElse(0.0);
                int p90 = percentile(arr, 90);
                System.out.printf(Locale.US,
                        "    колькі разоў сустракаюцца: ад %d да %d (у палове выпадкаў <= %.1f, у сярэднім %.2f, у 90%% выпадкаў <= %d)%n",
                        arr[0], arr[arr.length - 1], median(arr), mean, p90);
                System.out.printf(Locale.US,
                        "    надзейнасць паўтораў: толькі 1 раз — %d, 2..4 разы — %d, 5 і больш разоў — %d%n",
                        count1, count2to4, count5plus);
            }
        }
        System.out.println("======================");
    }

    private static double median(int[] sorted) {
        int n = sorted.length;
        if (n == 0) {
            return 0.0;
        }
        if (n % 2 == 1) {
            return sorted[n / 2];
        }
        return (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0;
    }

    private static int percentile(int[] sorted, int p) {
        int n = sorted.length;
        if (n == 0) {
            return 0;
        }
        int idx = (int) Math.ceil((p / 100.0) * n) - 1;
        return sorted[Math.max(0, Math.min(idx, n - 1))];
    }
}
