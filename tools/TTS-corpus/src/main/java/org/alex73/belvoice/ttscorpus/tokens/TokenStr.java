package org.alex73.belvoice.ttscorpus.tokens;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Клас для канвертацыі гукаў паміж тэкставым фарматам IPA (які фармуецца ў {@link org.alex73.fanetyka.impl.str.ToStringIPA})
 * і байтавымі токенамі, і наадварот - з байтавых токенаў у IPA (але тады націск ставіцца перад самай галоснай).
 * <p>
 * Спіс токенаў загружаецца з рэсурсу {@code token_str.txt}.
 */
public class TokenStr {
    static final char IPA_STRESS = 'ˈ';

    /**
     * Прыкмета таго, ці з'яўляецца токен галосным гукам.
     */
    private static final boolean[] isVowel;

    /**
     * Прыкмета таго, ці з'яўляецца токен пунктуацыяй.
     */
    private static final boolean[] isPunctuation;

    /**
     * Адлюстраванне байтавага токена ў радковы запіс.
     */
    public static final List<String> token2str;

    /**
     * Адлюстраванне радка токена ў байтавы ідэнтыфікатар.
     */
    private static final Map<String, Byte> str2token;

    /**
     * Максімальная даўжыня радка токена.
     */
    private static final int maxTokenStrLen;

    static {
        List<String> t2s = new ArrayList<>();
        Map<String, Byte> s2t = new HashMap<>();
        int maxLen = 0;
        Pattern unicodeEscape = Pattern.compile("\\\\u([0-9a-fA-F]{4})");
        isVowel = new boolean[256];
        isPunctuation = new boolean[256];
        int tokenIndex = 0;
        try (BufferedReader rd = new BufferedReader(new InputStreamReader(TokenStr.class.getResourceAsStream("token_str.txt"), StandardCharsets.UTF_8))) {
            String s;
            while ((s = rd.readLine()) != null) {
                s = s.replaceAll("#.*", "").trim();
                isVowel[tokenIndex] = s.contains("[vowel]");
                isPunctuation[tokenIndex] = s.contains("[punctuation]");
                s = s.replace("[vowel]", "").replace("[punctuation]", "");
                s = s.trim();
                if (s.isEmpty()) {
                    continue;
                }
                // Замяняем юнікодныя escape-паслядоўнасці на адпаведныя сімвалы
                s = unicodeEscape.matcher(s).replaceAll(m -> Matcher.quoteReplacement(String.valueOf((char) Integer.parseInt(m.group(1), 16))));
                // Замяняем націск acute accent на combining acute accent
                s = s.replaceAll("\u00B4", "\u0301");
                s2t.put(s, (byte) t2s.size());
                t2s.add(s);
                tokenIndex++;
                maxLen = Math.max(maxLen, s.length());
            }
        } catch (Exception ex) {
            throw new ExceptionInInitializerError(ex);
        }
        token2str = Collections.unmodifiableList(t2s);
        str2token = Collections.unmodifiableMap(s2t);
        maxTokenStrLen = maxLen;
    }

    public static boolean isVowel(byte token) {
        int idx = token & 0xFF;
        return idx < isVowel.length && isVowel[idx];
    }

    public static boolean isPunctuation(byte token) {
        int idx = token & 0xFF;
        return idx < isPunctuation.length && isPunctuation[idx];
    }


    public static String token2str(byte token) {
        return token2str.get(token & 0xFF);
    }

    /**
     * Канвертуе радок гукаў у масіў байтавых токенаў.
     * <p>
     * Выкарыстоўвае прагны пошук найдаўжэйшага супадзення з вядомымі токенамі (даўжынёй да {@link #maxTokenStrLen}).
     *
     * @param s радок з гукамі ў фармаце TTS
     * @return масіў байтавых ідэнтыфікатараў токенаў
     * @throws IllegalArgumentException калі сустракаецца невядомы токен
     */
    public static byte[] str2tokens(String s) {
        ByteArrayOutputStream tokens = new ByteArrayOutputStream();
        boolean wasStress = false;
        for (int i = 0; i < s.length(); ) {
            if (s.charAt(i) == IPA_STRESS) {
                // націск - проста захоўваем для галоснай
                if (wasStress) {
                    throw new IllegalArgumentException("Double IPA stress in string: '" + s + "'");
                }
                wasStress = true;
                i++;
                continue;
            }
            boolean found = false;
            // Шукаем найдаўжэйшы вядомы токен, пачынаючы з maxTokenStrLen
            for (int len = Math.min(maxTokenStrLen, s.length() - i); len > 0; len--) {
                String sub = s.substring(i, i + len);
                Byte token = str2token.get(sub);
                if (token != null && isVowel(token) && wasStress) {
                    // stressed vowel
                    token = str2token.get(IPA_STRESS + sub);
                    if (token == null) {
                        throw new IllegalArgumentException("Invalid vowel with stress in string: '" + s + "'");
                    }
                    wasStress = false;
                }
                if (token != null) {
                    tokens.write(token);
                    i += len;
                    found = true;
                    break;
                }
            }
            if (!found) {
                String tokenBefore = s.substring(Math.max(0, i - 6), i);
                String tokenPart = s.substring(i, Math.min(i + 6, s.length()));
                String o = tokenBefore + "|" + tokenPart + ": ";
                for (char c : tokenPart.toCharArray()) {
                    o += String.format("%c (\\u%04x) ",c, (int)c);
                }
                throw new IllegalArgumentException("Unknown token in string: " + o);
            }
        }
        if (wasStress) {
            throw new IllegalArgumentException("Stress without vowel in string: '" + s + "'");
        }
        return tokens.toByteArray();
    }

    /**
     * Канвертуе частку масіва байтавых токенаў назад у радок гукаў.
     *
     * @param tokens масіў байтавых токенаў
     * @param from   пачатковы індэкс (уключна)
     * @param to     канчатковы індэкс (выключна)
     * @return адноўлены радок з гукамі ў фармаце TTS
     */
    public static String tokens2str(byte[] tokens, int from, int to) {
        StringBuilder sb = new StringBuilder();
        for (int i = from; i < to; i++) {
            sb.append(token2str.get(tokens[i] & 0xFF));
        }
        return sb.toString();
    }

    /**
     * Канвертуе масіў байтавых токенаў назад у радок гукаў.
     *
     * @param tokens масіў байтавых токенаў
     * @return адноўлены радок з гукамі ў фармаце TTS
     */
    public static String tokens2str(byte[] tokens) {
        return tokens2str(tokens, 0, tokens.length);
    }
}
