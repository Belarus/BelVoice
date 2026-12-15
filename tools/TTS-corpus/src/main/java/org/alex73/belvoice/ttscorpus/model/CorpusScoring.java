package org.alex73.belvoice.ttscorpus.model;

import java.util.Collections;
import java.util.EnumMap;
import java.util.Map;

/**
 * Агульны разлік вагі прыкмет і карыснасці сказаў па прагным алгарытме
 * з квадратычным змяншэннем вагі пры паўторах у корпусе.
 */
public final class CorpusScoring {
    public static final Map<FeatureType, Double> DEFAULT_FEATURE_WEIGHTS = Map.of(
            FeatureType.DIPHONE, 100.0,
            FeatureType.TRIPHONE, 10.0
    );

    private CorpusScoring() {
    }

    public static Map<FeatureType, Double> normalizeWeights(Map<FeatureType, Double> weights) {
        Map<FeatureType, Double> normalized = new EnumMap<>(FeatureType.class);
        for (FeatureType type : FeatureType.values()) {
            normalized.put(type, weights != null ? weights.getOrDefault(type, 0.0) : 0.0);
        }
        return Collections.unmodifiableMap(normalized);
    }

    public static double[] toWeightArray(Map<FeatureType, Double> featureWeights) {
        double[] weights = new double[FeatureType.values().length];
        for (FeatureType type : FeatureType.values()) {
            weights[type.ordinal()] = featureWeights.getOrDefault(type, 0.0);
        }
        return weights;
    }

    /**
     * Вылічвае бягучую вагу адной прыкметы з улікам квадратычнага змяншэння:
     * {@code baseWeight / ((1 + count) * (1 + count))}.
     */
    public static double calculateFeatureWeight(Feature feature,
                                                Map<Feature, Integer> corpusFeatureCounts,
                                                Map<FeatureType, Double> featureWeights) {
        double baseWeight = featureWeights.getOrDefault(feature.type(), 0.0);
        if (baseWeight <= 0.0) {
            return 0.0;
        }
        int count = corpusFeatureCounts.getOrDefault(feature, 0);
        long denom = (long) (1 + count) * (1 + count);
        return baseWeight / denom;
    }

    /**
     * Сумарная карыснасць усіх прыкмет сказа (без нармалізацыі на колькасць слоў).
     */
    public static double calculateTotalWeight(int[] candidateFeatureIds,
                                              int[] corpusFeatureCounts,
                                              FeatureRegistry registry,
                                              double[] weightsByType) {
        double totalWeight = 0.0;
        for (int id : candidateFeatureIds) {
            Feature feature = registry.getFeature(id);
            double baseWeight = weightsByType[feature.type().ordinal()];
            if (baseWeight <= 0.0) {
                continue;
            }
            int count = (id < corpusFeatureCounts.length) ? corpusFeatureCounts[id] : 0;
            long denom = (long) (1 + count) * (1 + count);
            totalWeight += baseWeight / denom;
        }
        return totalWeight;
    }

    /**
     * Сумарная карыснасць усіх прыкмет сказа (без нармалізацыі на колькасць слоў).
     */
    public static double calculateTotalWeight(int[] candidateFeatureIds,
                                              Map<Feature, Integer> corpusFeatureCounts,
                                              FeatureRegistry registry,
                                              Map<FeatureType, Double> featureWeights) {
        double totalWeight = 0.0;
        for (int id : candidateFeatureIds) {
            double weight = calculateFeatureWeight(registry.getFeature(id), corpusFeatureCounts, featureWeights);
            if (weight > 0.0) {
                totalWeight += weight;
            }
        }
        return totalWeight;
    }

    /**
     * Вылічвае карыснасць (score) кандыдата з улікам квадратычнага змяншэння вагі
     * і нармалізацыяй на агульную колькасць слоў у сказе.
     */
    public static double calculateScore(int[] candidateFeatureIds,
                                        int wordsCount,
                                        int[] corpusFeatureCounts,
                                        FeatureRegistry registry,
                                        double[] weightsByType) {
        if (wordsCount <= 0) {
            return 0.0;
        }
        return calculateTotalWeight(candidateFeatureIds, corpusFeatureCounts, registry, weightsByType) / wordsCount;
    }

    /**
     * Вылічвае карыснасць (score) кандыдата з улікам квадратычнага змяншэння вагі
     * і нармалізацыяй на агульную колькасць слоў у сказе.
     */
    public static double calculateScore(int[] candidateFeatureIds,
                                        int wordsCount,
                                        Map<Feature, Integer> corpusFeatureCounts,
                                        FeatureRegistry registry,
                                        Map<FeatureType, Double> featureWeights) {
        if (wordsCount <= 0) {
            return 0.0;
        }
        return calculateTotalWeight(candidateFeatureIds, corpusFeatureCounts, registry, featureWeights) / wordsCount;
    }
}
