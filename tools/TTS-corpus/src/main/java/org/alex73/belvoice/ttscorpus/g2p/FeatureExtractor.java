package org.alex73.belvoice.ttscorpus.g2p;

import org.alex73.belvoice.ttscorpus.model.*;
import org.alex73.belvoice.ttscorpus.tokens.TokenStr;

import java.util.*;

/**
 * Вымае фанетычныя прыкметы (diphone, triphone, phonetic rules) з фанетычнай транскрыпцыі
 * і графіка-тэкставыя n-грамы (digraph, trigraph) з тэксту слоў.
 * <p>
 * TODO: перарабіць вызначэнне фанетычных правілаў з BelG2P
 */
public final class FeatureExtractor {
    private FeatureExtractor() {
    }

    /**
     * Запаўняе транскрыпцыю і фанетычныя правілы ў SentenceData з G2PResult.
     */
    public static void importFeaturesFromG2PResult(SentenceData data, G2PResult r) {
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
    public static Map<Feature, Integer> extractFeatures(SentenceData data) {
        Map<Feature, Integer> counts = new LinkedHashMap<>();
        if (CorpusScoring.FEATURE_WEIGHTS.containsKey(FeatureType.DIGRAPH)) {
            addFeatureCounts(counts, FeatureType.DIGRAPH, textWindows(data.text(), 2));
        }
        if (CorpusScoring.FEATURE_WEIGHTS.containsKey(FeatureType.TRIGRAPH)) {
            addFeatureCounts(counts, FeatureType.TRIGRAPH, textWindows(data.text(), 3));
        }
        byte[] tokens = TokenStr.str2tokens(data.transcription());
        if (CorpusScoring.FEATURE_WEIGHTS.containsKey(FeatureType.DIPHONE)) {
            addFeatureCounts(counts, FeatureType.DIPHONE, phonemesWindows(tokens, 2));
        }
        if (CorpusScoring.FEATURE_WEIGHTS.containsKey(FeatureType.TRIPHONE)) {
            addFeatureCounts(counts, FeatureType.TRIPHONE, phonemesWindows(tokens, 3));
        }
        if (CorpusScoring.FEATURE_WEIGHTS.containsKey(FeatureType.PUNCTUATION)) {
            addFeatureCounts(counts, FeatureType.PUNCTUATION, punctuations(tokens));
        }
        if (CorpusScoring.FEATURE_WEIGHTS.containsKey(FeatureType.PHONETIC_RULE)) {
            addSplitFeatureCounts(counts, FeatureType.PHONETIC_RULE, data.phoneticRule());
        }
        return counts;
    }

    public static List<String> extractDiphones(String transcription) {
        return phonemesWindows(TokenStr.str2tokens(transcription), 2);
    }

    private static void addFeatureCounts(Map<Feature, Integer> counts, FeatureType type, List<String> values) {
        for (String val : values) {
            counts.merge(new Feature(type, val), 1, Integer::sum);
        }
    }

    private static void addSplitFeatureCounts(Map<Feature, Integer> counts, FeatureType type, String semicolonValues) {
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
        String lower = text.toLowerCase();
        List<String> result = new ArrayList<>();
        for (int i = 0; i < lower.length(); i++) {
            if (lower.charAt(i) == ' ' || lower.charAt(i) == '\u0301') { // combining acute accent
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
    static List<String> phonemesWindows(byte[] tokens, int n) {
        List<String> result = new ArrayList<>();
        // Перабіраем усе магчымыя пачатковыя пазіцыі для акна
        for (int i = 0; i < tokens.length; i++) {
            // Прапускаем прагал (токен 0): акно не можа пачынацца з прагала
            if (tokens[i] == 0) {
                continue;
            }
            // Прапускаем токены пунктуацыі: акно не можа пачынацца з пунктуацыі
            if (TokenStr.isPunctuation(tokens[i])) {
                continue;
            }

            int count = 0;
            int j = i;
            // Рухаемся наперад, пакуль не набяром роўна n значных токенаў
            while (j < tokens.length && count < n) {
                // Спыняемся на токенах пунктуацыі
                if (TokenStr.isPunctuation(tokens[j])) {
                    break;
                }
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

    /**
     * Выбірае пунктуацыйныя токены.
     */
    static List<String> punctuations(byte[] tokens) {
        List<String> result = new ArrayList<>();
        for (int i = 0; i < tokens.length; i++) {
            if (TokenStr.isPunctuation(tokens[i])) {
                result.add(TokenStr.tokens2str(tokens, i, i + 1));
            }
        }
        return result;
    }
}
