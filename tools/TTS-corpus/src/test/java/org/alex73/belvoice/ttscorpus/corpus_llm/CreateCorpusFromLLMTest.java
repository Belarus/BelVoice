package org.alex73.belvoice.ttscorpus.corpus_llm;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.sun.net.httpserver.HttpServer;
import org.alex73.belvoice.ttscorpus.corpus_texts.CreateCorpusFromTexts;
import org.alex73.belvoice.ttscorpus.g2p.FeatureExtractor;
import org.alex73.belvoice.ttscorpus.g2p.G2PBelVoiceClient;
import org.alex73.belvoice.ttscorpus.model.FeatureType;
import org.alex73.belvoice.ttscorpus.model.G2PResult;
import org.alex73.belvoice.ttscorpus.model.SentenceData;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.PrintStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

class CreateCorpusFromLLMTest {
    private static final Gson GSON = new Gson();

    static class MockG2PService extends G2PBelVoiceClient {
        private final Map<String, G2PResult> responses = new HashMap<>();

        void mock(String input, String normalized, String transcription, List<String> rules) {
            responses.put(input, new G2PResult(normalized, transcription, rules));
        }

        @Override
        public G2PResult transcribe(String text) {
            G2PResult r = responses.get(text);
            if (r == null) {
                throw new RuntimeException("Unexpected text in mock G2P: " + text);
            }
            return r;
        }
    }

    @Test
    void llmClientSendsOpenAiCompatibleRestRequestAndParsesReply() throws Exception {
        AtomicReference<String> capturedAuth = new AtomicReference<>();
        AtomicReference<String> capturedPath = new AtomicReference<>();
        AtomicReference<JsonObject> capturedBody = new AtomicReference<>();

        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/v1/chat/completions", exchange -> {
            capturedPath.set(exchange.getRequestURI().getPath());
            capturedAuth.set(exchange.getRequestHeaders().getFirst("Authorization"));
            String reqBody = new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
            capturedBody.set(GSON.fromJson(reqBody, JsonObject.class));

            JsonObject message = new JsonObject();
            message.addProperty("role", "assistant");
            message.addProperty("content", "Шэры дождж ідзе за акном.\nДзе мой новы сшытак?");
            JsonObject choice = new JsonObject();
            choice.add("message", message);
            JsonArray choices = new JsonArray();
            choices.add(choice);
            JsonObject resp = new JsonObject();
            resp.add("choices", choices);

            byte[] bytes = GSON.toJson(resp).getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, bytes.length);
            try (OutputStream os = exchange.getResponseBody()) {
                os.write(bytes);
            }
        });
        server.start();
        try {
            int port = server.getAddress().getPort();
            LLMClient client = new LLMClient("http://127.0.0.1:" + port + "/v1/chat/completions", "test-model", "test-key");
            String result = client.generate("sys", "user prompt");

            assertEquals("/v1/chat/completions", capturedPath.get());
            assertEquals("Bearer test-key", capturedAuth.get());
            assertEquals("test-model", capturedBody.get().get("model").getAsString());
            assertEquals(2, capturedBody.get().getAsJsonArray("messages").size());
            assertTrue(result.contains("Шэры дождж ідзе за акном."));
        } finally {
            server.stop(0);
        }
    }

    @Test
    void llmClientThrowsOnHttpError() throws Exception {
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/v1/chat/completions", exchange -> {
            byte[] bytes = "{\"error\":{\"message\":\"Bad model\"}}".getBytes(StandardCharsets.UTF_8);
            exchange.sendResponseHeaders(400, bytes.length);
            try (OutputStream os = exchange.getResponseBody()) {
                os.write(bytes);
            }
        });
        server.start();
        try {
            int port = server.getAddress().getPort();
            LLMClient client = new LLMClient("http://127.0.0.1:" + port + "/v1/chat/completions", "test-model", null);
            RuntimeException ex = assertThrows(RuntimeException.class, () -> client.generate("hello"));
            assertTrue(ex.getMessage().contains("400"));
        } finally {
            server.stop(0);
        }
    }

    @Test
    void parseSentencesCleansMarkdownAndNumbersAndFiltersInvalidLines() {
        String raw = """
                ```
                1. Першы добры сказ.
                - Другі сказ з пытаннем?
                3) Трэці сказ з Latin words.
                У 2025 годзе быў снег.

                Чацвёрты выдатны сказ!
                ```
                """;
        List<String> parsed = CreateCorpusFromLLM.parseSentences(raw);
        assertEquals(List.of(
                "Першы добры сказ.",
                "Другі сказ з пытаннем?",
                "Чацвёрты выдатны сказ!"
        ), parsed);
    }

    @Test
    void containsAnyTargetValidatesWholeWordsAndBoundaryGroups() {
        List<String> words = List.of("рака", "марʼяжны");
        List<String> groups = List.of("ождж і", "ай мо");

        assertTrue(CreateCorpusFromLLM.containsAnyTarget("Рака цячэ ціха.", words, groups));
        assertTrue(CreateCorpusFromLLM.containsAnyTarget("Мар'яжны вечар наступіў.", words, groups));
        assertTrue(CreateCorpusFromLLM.containsAnyTarget("Дождж ідзе па вуліцы.", words, groups));
        assertTrue(CreateCorpusFromLLM.containsAnyTarget("З беларускай мовай лягчэй.", words, groups));

        assertFalse(CreateCorpusFromLLM.containsAnyTarget("Каракас стаіць на гары.", words, groups));
        assertFalse(CreateCorpusFromLLM.containsAnyTarget("Дождж, ідзе ціха.", words, groups));
        assertFalse(CreateCorpusFromLLM.containsAnyTarget("Сёння добры дзень.", words, groups));
    }

    @Test
    void selectTargetsPicksRandomWordsAndGroupsForMissingDiphones(@TempDir Path dir) throws IOException {
        Path dictFile = dir.resolve("dictionary.tsv");
        String dictContent = SentenceData.TSV_HEADER + "\n"
                + "\tрака\u0301\t\t\t\ta-b\t\t\n"
                + "\tмака\u0301\t\t\t\ta-b\t\t\n"
                + "\tлака\u0301\t\t\t\ta-b\t\t\n"
                + "\tкава\u0301\t\t\t\ta-b\t\t\n"
                + "\tсова\u0301\t\t\t\ta-b\t\t\n"
                + "о\u0301ждж і\tдо\u0301ждж ідзе\u0301\t\t\t\tb ʋʲ\t\t\n"
                + "а\u0301ждж і\tстра\u0301ждж ідзе\u0301\t\t\t\tb ʋʲ\t\t\n"
                + "у\u0301ждж і\tму\u0301ждж ідзе\u0301\t\t\t\tb ʋʲ\t\t\n"
                + "\tпо\u0301ле\t\t\t\tab\t\t\n";
        Files.writeString(dictFile, dictContent, StandardCharsets.UTF_8);

        Path outputFile = dir.resolve("corpus.tsv");
        SentenceData existing = new SentenceData("стары сказ");
        FeatureExtractor.fillFeatures(existing, new G2PResult("ста\u0301ры сказ", "ˈab", List.of()));
        SentenceData.writeTsv(outputFile, List.of(existing));

        Dictionary dict = new Dictionary(dictFile);
        Set<String> pickedWords = new HashSet<>();
        Set<String> pickedGroups = new HashSet<>();

        for (int seed = 1; seed <= 20; seed++) {
            CreateCorpusFromLLM generator = new CreateCorpusFromLLM(
                    dict,
                    outputFile,
                    new MockG2PService(),
                    new LLMClient(),
                    Map.of(FeatureType.DIPHONE, 100.0),
                    2,
                    1,
                    1,
                    new Random(seed)
            );
            CreateCorpusFromLLM.TargetSelection selection = generator.selectTargets();
            assertEquals(1, selection.words().size());
            assertEquals(1, selection.groups().size());

            String word = selection.words().get(0);
            String group = selection.groups().get(0);
            assertFalse(word.contains("\u0301"));
            assertFalse(group.contains("\u0301"));
            assertNotEquals("поле", word, "Already-covered diphone should not displace uncovered ones");
            assertTrue(Set.of("ождж і", "аждж і", "уждж і").contains(group));
            pickedWords.add(word);
            pickedGroups.add(group);
        }

        assertTrue(pickedWords.size() > 1, "Word selection should be random across dictionary entries");
        assertTrue(pickedGroups.size() > 1, "Group selection should be random across dictionary entries");
    }

    @Test
    void generateCorpusRejectsSentencesWithoutTargetsAndAppendsAccepted(@TempDir Path dir) throws Exception {
        Path dictFile = dir.resolve("dictionary.tsv");
        String dictContent = SentenceData.TSV_HEADER + "\n"
                + "\tрака\u0301\t\t\t\ta-b\t\t\n"
                + "о\u0301ждж і\tдо\u0301ждж ідзе\u0301\t\t\t\tb ʋʲ\t\t\n";
        Files.writeString(dictFile, dictContent, StandardCharsets.UTF_8);

        Path outputFile = dir.resolve("corpus.tsv");
        MockG2PService g2p = new MockG2PService();
        g2p.mock("Рака цячэ ціха.", "рака\u0301 цячэ\u0301 ці\u0301ха.", "ab", List.of());
        g2p.mock("Дождж ідзе па вуліцы.", "до\u0301ждж ідзе\u0301 па ву\u0301ліцы.", "bʋʲa", List.of());

        AtomicReference<String> capturedPrompt = new AtomicReference<>();
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/v1/chat/completions", exchange -> {
            String reqBody = new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
            JsonObject reqJson = GSON.fromJson(reqBody, JsonObject.class);
            capturedPrompt.set(reqJson.getAsJsonArray("messages").get(1).getAsJsonObject().get("content").getAsString());

            String content = "Сёння добры дзень.\nРака цячэ ціха.\nДождж ідзе па вуліцы.";
            JsonObject message = new JsonObject();
            message.addProperty("role", "assistant");
            message.addProperty("content", content);
            JsonObject choice = new JsonObject();
            choice.add("message", message);
            JsonArray choices = new JsonArray();
            choices.add(choice);
            JsonObject resp = new JsonObject();
            resp.add("choices", choices);

            byte[] bytes = GSON.toJson(resp).getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, bytes.length);
            try (OutputStream os = exchange.getResponseBody()) {
                os.write(bytes);
            }
        });
        server.start();
        PrintStream origOut = System.out;
        ByteArrayOutputStream outCapture = new ByteArrayOutputStream();
        try {
            System.setOut(new PrintStream(outCapture, true, StandardCharsets.UTF_8));
            int port = server.getAddress().getPort();
            LLMClient llm = new LLMClient("http://127.0.0.1:" + port + "/v1/chat/completions", "test-model", null);

            CreateCorpusFromLLM generator = new CreateCorpusFromLLM(
                    new Dictionary(dictFile),
                    outputFile,
                    g2p,
                    llm,
                    CreateCorpusFromTexts.DEFAULT_FEATURE_WEIGHTS,
                    15,
                    1,
                    2,
                    new Random(7)
            );
            generator.generateCorpus(6);
        } finally {
            System.setOut(origOut);
            server.stop(0);
        }

        String stdout = outCapture.toString(StandardCharsets.UTF_8);
        assertTrue(stdout.contains("Адкінулі сказ \"Сёння добры дзень.\" бо ў ім няма патрэбных слоў ці злучэнняў"));
        assertTrue(capturedPrompt.get().contains("СЛОВЫ ДЛЯ СТВАРЭННЯ СКАЗАЎ: рака"));
        assertTrue(capturedPrompt.get().contains("ЗЛУЧЭННІ ДЛЯ СТВАРЭННЯ СКАЗАЎ: ождж і"));

        List<SentenceData> rows = SentenceData.readTsv(outputFile);
        assertNotNull(rows);
        assertEquals(2, rows.size());
        assertEquals("рака\u0301 цячэ\u0301 ці\u0301ха.", rows.get(0).text());
        assertEquals("до\u0301ждж ідзе\u0301 па ву\u0301ліцы.", rows.get(1).text());
    }

    @Test
    void generateCorpusSelectsBestVariantViaRestAndAppendsToOutput(@TempDir Path dir) throws Exception {
        Path dictFile = dir.resolve("dictionary.tsv");
        String dictContent = SentenceData.TSV_HEADER + "\n"
                + "\tрака\u0301\t\t\t\ta-b;b-c\ta-b-c\t\n"
                + "\tдо\u0301ждж\t\t\t\td-e;e-f\td-e-f\t\n"
                + "о\u0301ждж і\tдо\u0301ждж ідзе\u0301\t\t\t\tf ɡ\tf ɡ h\t\n";
        Files.writeString(dictFile, dictContent, StandardCharsets.UTF_8);

        Path outputFile = dir.resolve("corpus.tsv");
        SentenceData existing = new SentenceData("стары сказ");
        FeatureExtractor.fillFeatures(existing, new G2PResult("ста\u0301ры сказ", "ˈab", List.of()));
        SentenceData.writeTsv(outputFile, List.of(existing));

        MockG2PService g2p = new MockG2PService();
        // Variant 1 covers only 1 diphone
        g2p.mock("Рака цячэ.", "рака\u0301 цячэ\u0301.", "ab", List.of("R1"));
        // Variant 2 covers 3 distinct diphones & 2 triphones -> higher totalGain
        g2p.mock("Рака шуміць пад дождж!", "рака\u0301 шумі\u0301ць пад до\u0301ждж!", "abʋɣ", List.of("R2"));
        g2p.mock("Ці ідзе дождж і снег?", "ці ідзе\u0301 до\u0301ждж і снег?", "bʋɣa", List.of());

        AtomicInteger callCount = new AtomicInteger();
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/v1/chat/completions", exchange -> {
            exchange.getRequestBody().readAllBytes();
            int n = callCount.incrementAndGet();
            String content = (n % 2 == 1)
                    ? "Рака цячэ."
                    : "Рака шуміць пад дождж!\nЦі ідзе дождж і снег?";

            JsonObject message = new JsonObject();
            message.addProperty("role", "assistant");
            message.addProperty("content", content);
            JsonObject choice = new JsonObject();
            choice.add("message", message);
            JsonArray choices = new JsonArray();
            choices.add(choice);
            JsonObject resp = new JsonObject();
            resp.add("choices", choices);

            byte[] bytes = GSON.toJson(resp).getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, bytes.length);
            try (OutputStream os = exchange.getResponseBody()) {
                os.write(bytes);
            }
        });
        server.start();
        try {
            int port = server.getAddress().getPort();
            LLMClient llm = new LLMClient("http://127.0.0.1:" + port + "/v1/chat/completions", "test-model", null);

            CreateCorpusFromLLM generator = new CreateCorpusFromLLM(
                    new Dictionary(dictFile),
                    outputFile,
                    g2p,
                    llm,
                    CreateCorpusFromTexts.DEFAULT_FEATURE_WEIGHTS,
                    15,
                    2,
                    3,
                    new Random(42)
            );
            generator.generateCorpus(6);

            List<SentenceData> rows = SentenceData.readTsv(outputFile);
            assertNotNull(rows);
            assertEquals(3, rows.size());
            assertEquals("стары сказ", rows.get(0).text());
            assertEquals(CreateCorpusFromLLM.LLM_GROUP, rows.get(1).group());
            assertEquals("рака\u0301 шумі\u0301ць пад до\u0301ждж!", rows.get(1).text());
            assertEquals("ці ідзе\u0301 до\u0301ждж і снег?", rows.get(2).text());
        } finally {
            server.stop(0);
        }
    }
}
