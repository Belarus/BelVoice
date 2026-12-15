package org.alex73.belvoice.ttscorpus.model;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Патокабяспечны рэестр прыкмет: кадуе {@link Feature} у кампактны {@code int} ідэнтыфікатар.
 */
public final class FeatureRegistry {
    private final Map<Feature, Integer> featureToId = new ConcurrentHashMap<>();
    private final List<Feature> idToFeature = new ArrayList<>();

    /**
     * Вяртае існуючы або стварае новы {@code int} ідэнтыфікатар для прыкметы.
     */
    public int getOrCreateId(Feature feature) {
        Integer id = featureToId.get(feature);
        if (id != null) {
            return id;
        }
        synchronized (this) {
            id = featureToId.get(feature);
            if (id != null) {
                return id;
            }
            int newId = idToFeature.size();
            idToFeature.add(feature);
            featureToId.put(feature, newId);
            return newId;
        }
    }

    /**
     * Вяртае прыкмету па яе ідэнтыфікатары.
     */
    public Feature getFeature(int id) {
        return idToFeature.get(id);
    }

    /**
     * Вяртае колькасць зарэгістраваных прыкмет.
     */
    public synchronized int size() {
        return idToFeature.size();
    }
}
