package org.alex73.belvoice.ttscorpus.g2p;

import org.alex73.belvoice.ttscorpus.model.Feature;
import org.alex73.belvoice.ttscorpus.model.FeatureType;
import org.alex73.belvoice.ttscorpus.model.G2PResult;
import org.alex73.belvoice.ttscorpus.model.SentenceData;
import org.alex73.belvoice.ttscorpus.tokens.TokenStr;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Вымае фанетычныя прыкметы (diphone, triphone, phonetic rules) з фанетычнай транскрыпцыі
 * і графіка-тэкставыя n-грамы (digraph, trigraph) з тэксту слоў.
 *
 * TODO: перарабіць вызначэнне фанетычных правілаў з BelG2P
 */
public final class FeatureExtractor {
    private FeatureExtractor() {
    }

    /**
     * Запаўняе транскрыпцыю і фанетычныя правілы ў SentenceData з G2PResult.
     */
    public static void fillFeatures(SentenceData data, G2PResult r) {
        if (data == null || r == null) {
            return;
        }
        data.setTranscription(r.transcription());
        if (r.rules() != null && !r.rules().isEmpty()) {
            Set<String> rules = new LinkedHashSet<>(r.rules());
            data.setPhoneticRules(String.join(";", rules));
        } else {
            data.setPhoneticRules(null);
        }
    }

    /**
     * Вылічвае ўсе прыкметы і іх колькасці непасрэдна з тэксту, транскрыпцыі і фанетычных правілаў {@link SentenceData}.
     */
    public static Map<Feature, Integer> extractFeatureCounts(SentenceData data) {
        Map<Feature, Integer> counts = new LinkedHashMap<>();
        if (data == null) {
            return counts;
        }
        if (data.text() != null && !data.text().isEmpty()) {
            addFeatureCounts(counts, FeatureType.DIGRAPH, textWindows(data.text(), 2));
            addFeatureCounts(counts, FeatureType.TRIGRAPH, textWindows(data.text(), 3));
        }
        if (data.transcription() != null && !data.transcription().isEmpty()) {
            byte[] tokens = TokenStr.str2tokens(data.transcription());
            addFeatureCounts(counts, FeatureType.DIPHONE, windows(tokens, 2));
            addFeatureCounts(counts, FeatureType.TRIPHONE, windows(tokens, 3));
        }
        addSemicolonFeatureCounts(counts, FeatureType.PHONETIC_RULE, data.phoneticRule());
        return counts;
    }

    public static List<String> extractDiphones(String transcription) {
        if (transcription == null || transcription.isEmpty()) {
            return Collections.emptyList();
        }
        return windows(TokenStr.str2tokens(transcription), 2);
    }

    public static List<String> extractFeatures(SentenceData data, FeatureType type) {
        if (data == null || type == null) {
            return Collections.emptyList();
        }
        return switch (type) {
            case DIGRAPH -> data.text() != null && !data.text().isEmpty()
                    ? textWindows(data.text(), 2) : Collections.emptyList();
            case TRIGRAPH -> data.text() != null && !data.text().isEmpty()
                    ? textWindows(data.text(), 3) : Collections.emptyList();
            case DIPHONE -> extractDiphones(data.transcription());
            case TRIPHONE -> data.transcription() != null && !data.transcription().isEmpty()
                    ? windows(TokenStr.str2tokens(data.transcription()), 3) : Collections.emptyList();
            case PHONETIC_RULE -> splitSemicolonValues(data.phoneticRule());
            default -> Collections.emptyList();
        };
    }

    private static void addFeatureCounts(Map<Feature, Integer> counts, FeatureType type, List<String> values) {
        for (String val : values) {
            counts.merge(new Feature(type, val), 1, Integer::sum);
        }
    }

    private static List<String> splitSemicolonValues(String semicolonValues) {
        if (semicolonValues == null || semicolonValues.isEmpty()) {
            return Collections.emptyList();
        }
        List<String> result = new ArrayList<>();
        int len = semicolonValues.length();
        int start = 0;
        for (int i = 0; i <= len; i++) {
            if (i == len || semicolonValues.charAt(i) == ';') {
                if (i > start) {
                    result.add(semicolonValues.substring(start, i));
                }
                start = i + 1;
            }
        }
        return result;
    }

    private static void addSemicolonFeatureCounts(Map<Feature, Integer> counts, FeatureType type, String semicolonValues) {
        if (semicolonValues == null || semicolonValues.isEmpty()) {
            return;
        }
        int len = semicolonValues.length();
        int start = 0;
        for (int i = 0; i <= len; i++) {
            if (i == len || semicolonValues.charAt(i) == ';') {
                if (i > start) {
                    counts.merge(new Feature(type, semicolonValues.substring(start, i)), 1, Integer::sum);
                }
                start = i + 1;
            }
        }
    }

    /**
     * Выбірае n-грамы літар (дыграфы, трыграфы) з тэксту.
     * Прабелы і камбінаваныя знакі захоўваюцца ў выніковым радку, але не ўлічваюцца пры падліку.
     */
    static List<String> textWindows(String text, int n) {
        if (text == null || n <= 0) {
            return Collections.emptyList();
        }
        String lower = text.toLowerCase();
        List<String> result = new ArrayList<>();
        for (int i = 0; i < lower.length(); i++) {
            if (lower.charAt(i) == ' ' || lower.charAt(i)=='\u0301') { // combining acute accent
                continue;
            }
            int count = 0;
            int j = i;
            while (j < lower.length() && count < n) {
                char c = lower.charAt(j);
                if (c != ' ' && c != '\u0301') { // combining acute accent
                    count++;
                }
                j++;
            }
            if (count == n) {
                while (j < lower.length() && lower.charAt(j) == '\u0301') { // combining acute accent
                    j++;
                }
                result.add(lower.substring(i, j));
            }
        }
        return result;
    }

    /**
     * Выбірае n-грамы фанетычных токенаў.
     * Кожнае акно павінна змяшчаць роўна n значных токенаў (не роўных 0).
     * Токен 0 (прагал) прапускаецца пры падліку колькасці токенаў,
     * але захоўваецца ў выніковым радку, калі знаходзіцца паміж значнымі токенамі.
     */
    static List<String> windows(byte[] tokens, int n) {
        if (tokens == null || n <= 0) {
            return Collections.emptyList();
        }
        List<String> result = new ArrayList<>();
        // Перабіраем усе магчымыя пачатковыя пазіцыі для акна
        for (int i = 0; i < tokens.length; i++) {
            // Прапускаем прагал (токен 0): акно не можа пачынацца з прагала
            if (tokens[i] == 0) {
                continue;
            }

            int count = 0;
            int j = i;
            // Рухаемся наперад, пакуль не набяром роўна n значных токенаў
            while (j < tokens.length && count < n) {
                // Пры разліку колькасці токенаў прапускаем токен з значэннем 0 (прагал)
                if (tokens[j] != 0) {
                    count++;
                }
                j++;
            }

            // Калі ўдалося знайсці акно з n значных токенаў, дадаем яго ў вынік
            // (дыяпазон ад i да j уключае ўсе значныя токены і прагалы паміж імі)
            if (count == n) {
                result.add(TokenStr.tokens2str(tokens, i, j));
            }
        }
        return result;
    }
}
