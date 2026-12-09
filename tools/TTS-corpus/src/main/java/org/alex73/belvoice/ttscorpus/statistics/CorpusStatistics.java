package org.alex73.belvoice.ttscorpus.statistics;

import org.alex73.belvoice.ttscorpus.corpus_texts.CreateCorpus;
import org.alex73.belvoice.ttscorpus.model.Feature;
import org.alex73.belvoice.ttscorpus.model.FeatureType;

import java.util.*;

/**
 * Вылічэнне і вывад статыстыкі па корпусе TTS.
 */
public final class CorpusStatistics {
    private CorpusStatistics() {
    }

    public static Map<FeatureType, Set<Feature>> collectAvailableFeatures(
            Collection<CreateCorpus.Candidate> initialCandidates,
            Collection<CreateCorpus.Candidate> rawCandidates) {
        Map<FeatureType, Set<Feature>> available = new EnumMap<>(FeatureType.class);
        for (CreateCorpus.Candidate c : initialCandidates) {
            for (Feature f : c.features()) {
                available.computeIfAbsent(f.type(), k -> new HashSet<>()).add(f);
            }
        }
        for (CreateCorpus.Candidate c : rawCandidates) {
            for (Feature f : c.features()) {
                available.computeIfAbsent(f.type(), k -> new HashSet<>()).add(f);
            }
        }
        return available;
    }

    public static void printCorpusStats(String label,
                                        List<CreateCorpus.Candidate> corpusCandidates,
                                        Map<Feature, Integer> featureCounts,
                                        Map<FeatureType, Set<Feature>> availableFeatures) {
        System.out.println("=== Статыстыка корпуса (" + label + ") ===");
        if (corpusCandidates.isEmpty()) {
            System.out.println("Корпус пусты (0 радкоў).");
            System.out.println("======================");
            return;
        }

        int totalWords = 0;
        int[] wordLengths = new int[corpusCandidates.size()];
        int[] charLengths = new int[corpusCandidates.size()];
        for (int i = 0; i < corpusCandidates.size(); i++) {
            CreateCorpus.Candidate c = corpusCandidates.get(i);
            int w = c.wordsCount();
            wordLengths[i] = w;
            charLengths[i] = c.data().text().length();
            totalWords += w;
        }
        Arrays.sort(wordLengths);
        Arrays.sort(charLengths);

        System.out.printf(Locale.US, "Усяго ў корпусе: %d сказаў, %d слоў%n", corpusCandidates.size(), totalWords);
        System.out.printf(Locale.US, "Даўжыня сказа (у словах): ад %d да %d (палова сказаў <= %.1f, у сярэднім %.2f)%n",
                wordLengths[0], wordLengths[wordLengths.length - 1],
                median(wordLengths), (double) totalWords / corpusCandidates.size());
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
            Set<Feature> poolFeatures = availableFeatures.getOrDefault(type, Set.of());
            if (counts.isEmpty() && poolFeatures.isEmpty()) {
                continue;
            }
            Collections.sort(counts);
            String typeName = switch (type) {
                case DIPHONE -> "Дыфоны (пары суседніх гукаў)";
                case TRIPHONE -> "Трыфоны (тройкі суседніх гукаў)";
                case PHONETIC_RULE -> "Фанетычныя правілы";
                default -> type.name();
            };
            if (!poolFeatures.isEmpty()) {
                double pct = 100.0 * counts.size() / poolFeatures.size();
                int uncovered = Math.max(0, poolFeatures.size() - counts.size());
                System.out.printf(Locale.US, "  %s: пакрыта %d з %d магчымых (%.1f%%, засталося непакрытых %d)%n",
                        typeName, counts.size(), poolFeatures.size(), pct, uncovered);
            } else {
                System.out.printf(Locale.US, "  %s: %d розных%n", typeName, counts.size());
            }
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
