package org.alex73.belvoice.ttscorpus.tokens;

import org.alex73.fanetyka.impl.Huk;
import org.alex73.fanetyka.impl.str.IPAReader;
import org.alex73.fanetyka.impl.str.ToStringIPA;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class TokenStrTest {
    // Правярае карэктнасць isVowel для ўсіх галосных токенаў (з націскам і без) і іх адпаведнасць Huk.halosnyja
    @Test
    void testIsVowel() {
        for (boolean stress : List.of(true, false)) {
            for (int token = 1; token < TokenStr.token2str.size(); token++) {
                if (TokenStr.isVowel((byte) token)) {
                    String tokenStr = TokenStr.token2str.get(token);
                    List<Huk> huki = IPAReader.parseIpa(tokenStr);
                    assertEquals(1, huki.size(), "Expected single Huk for token: " + tokenStr);
                }
            }
            for (Huk.BAZAVY_HUK b : Huk.halosnyja) {
                Huk h = new Huk("", b);
                h.stress = stress;
                String hukStr = new ToStringIPA().huk2str(h);
                byte[] tokens = TokenStr.str2tokens(hukStr);
                assertEquals(1, tokens.length, "Expected single token for Huk: " + hukStr);
                assertTrue(TokenStr.isVowel(tokens[0]), "Expected vowel in : " + hukStr);
            }
        }
    }

    // Правярае, што ўсе гукі маюць адпаведныя токены ў token2str і str2tokens
    @Test
    void testConvert() {
        for (Huk.POUNY_HUK ph : Huk.POUNY_HUK.values()) {
            String h = ToStringIPA.IPA_MAP.get(ph);
            byte[] tokens = TokenStr.str2tokens(h);
            assertEquals(1, tokens.length, "Expected single token for Huk: " + h);
        }
    }

    // Правярае зваротнае пераўтварэнне (токены -> радок -> токены) для ўсіх камбінацый з трох токенаў
    @Test
    void testTokenTriplesRoundTrip() {
        for (int i = 1; i < TokenStr.token2str.size(); i++) {
            byte t1 = (byte) i;
            if (TokenStr.isPunctuation(t1)) {
                continue; // прапускаем знакі прыпынку
            }
            for (int j = 1; j < TokenStr.token2str.size(); j++) {
                byte t2 = (byte) j;
                if (TokenStr.isPunctuation(t2) || t1 == t2) {
                    continue; // прапускаем
                }
                for (int k = 1; k < TokenStr.token2str.size(); k++) {
                    byte t3 = (byte) k;
                    if (TokenStr.isPunctuation(t3) || t2 == t3 ) {
                        continue; // прапускаем
                    }
                    byte[] original = new byte[]{t1, t2, t3};

                    String str = TokenStr.tokens2str(original);
                    byte[] parsed = TokenStr.str2tokens(str);

                    assertArrayEquals(original, parsed, () -> "Failed for triple [" + str + "]");

                    if (str.contains("ː")) {
                        continue;
                    }
                    List<Huk> huki = IPAReader.parseIpa(str);
                    String str2 = new ToStringIPA().toString(huki);
                    assertEquals(str.length(), str2.length(), () -> "Failed for triple \"" + str + "\" -> \"" + str + "\"");
                    String strWithoutStress = str.replace(""+TokenStr.IPA_STRESS, "");
                    String str2WithoutStress = str2.replace(""+TokenStr.IPA_STRESS, "");
                    assertEquals(strWithoutStress, str2WithoutStress, () -> "Failed for triple \"" + str + "\" -> \"" + str + "\"");
                }
            }
        }
    }

    // Правярае перанос націску ˈ з пазіцыі перад зычнымі на адпаведны галосны токен
    @Test
    void testStressBeforeConsonants() {
        byte[] singleConsonant = TokenStr.str2tokens("ˈma");
        assertArrayEquals(TokenStr.str2tokens("mˈa"), singleConsonant);
        assertEquals("mˈa", TokenStr.tokens2str(singleConsonant));

        byte[] cluster = TokenStr.str2tokens("ˈs\u032At\u032Arɔ");
        assertArrayEquals(TokenStr.str2tokens("s\u032At\u032Arˈɔ"), cluster);
        assertEquals("s\u032At\u032Arˈɔ", TokenStr.tokens2str(cluster));
    }

    // Правярае выкід IllegalArgumentException пры памылковых уваходных радках (падвойны націск, націск без галоснай, невядомыя сімвалы)
    @Test
    void testInvalidInputs() {
        assertThrows(IllegalArgumentException.class, () -> TokenStr.str2tokens("ˈˈa"));
        assertThrows(IllegalArgumentException.class, () -> TokenStr.str2tokens("ˈmˈa"));
        assertThrows(IllegalArgumentException.class, () -> TokenStr.str2tokens("ˈ"));
        assertThrows(IllegalArgumentException.class, () -> TokenStr.str2tokens("ˈm"));
        assertThrows(IllegalArgumentException.class, () -> TokenStr.str2tokens("mˈ"));
        assertThrows(IllegalArgumentException.class, () -> TokenStr.str2tokens("а"));
        assertThrows(IllegalArgumentException.class, () -> TokenStr.str2tokens("m@a"));
    }

    // Правярае апрацоўку прабела (токен 0), знакаў прыпынку і зваротнае пераўтварэнне фразы з пунктацыяй
    @Test
    void testSpaceAndPunctuation() {
        assertEquals(" ", TokenStr.token2str((byte) 0));
        assertFalse(TokenStr.isPunctuation((byte) 0));
        assertFalse(TokenStr.isVowel((byte) 0));

        String puncts = ",.?!;:—";
        byte[] punctTokens = TokenStr.str2tokens(puncts);
        assertEquals(puncts.length(), punctTokens.length);
        for (byte t : punctTokens) {
            assertTrue(TokenStr.isPunctuation(t), () -> "Expected punctuation for: " + TokenStr.token2str(t));
            assertFalse(TokenStr.isVowel(t));
        }

        String phrase = "mˈa, mɐ — t\u032Aˈɔ!";
        byte[] tokens = TokenStr.str2tokens(phrase);
        assertEquals(phrase, TokenStr.tokens2str(tokens));
    }

    // Правярае межавыя выпадкі: пусты радок і частковы дыяпазон у tokens2str(tokens, from, to)
    @Test
    void testEmptyAndSubrange() {
        assertArrayEquals(new byte[0], TokenStr.str2tokens(""));
        assertEquals("", TokenStr.tokens2str(new byte[0]));

        byte[] tokens = TokenStr.str2tokens("mˈamɐ");
        assertEquals("", TokenStr.tokens2str(tokens, 2, 2));
        assertEquals("ˈam", TokenStr.tokens2str(tokens, 1, 3));
    }

    // Правярае прагны пошук найдаўжэйшага токена для афрыкат, мяккіх і падоўжаных зычных
    @Test
    void testGreedyLongestToken() {
        for (String ipa : List.of("d͡ʐ", "t͡\u035Fsʲː", "z\u032Aː", "bʲː", "d\u032Aʲː")) {
            byte[] tokens = TokenStr.str2tokens(ipa);
            assertEquals(1, tokens.length, () -> "Expected single token for: " + ipa);
            assertEquals(ipa, TokenStr.tokens2str(tokens));
        }
    }
}
