package org.alex73.belvoice.ttscorpus.corpus_llm;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Thread-safe REST client for OpenAI-compatible {@code /v1/chat/completions} API.
 */
public class LLMClient {
    public static final String DEFAULT_URL = "http://127.0.0.1:4000/v1/chat/completions";
    //public static final String DEFAULT_MODEL = "gemini/gemini-4-hydrogen";
    public static final String DEFAULT_MODEL = "gemini/gemini-3.8-flash";
    public static final String DEFAULT_REASONING_EFFORT = "low";
    public static final Duration DEFAULT_TIMEOUT = Duration.ofSeconds(300);

    private static final Gson GSON = new Gson();

    private final URI endpoint;
    private final String model;
    private final String reasoningEffect;
    private final String apiKey;
    private final Duration timeout;
    private final HttpClient httpClient;

    public LLMClient() {
        this(DEFAULT_URL, DEFAULT_MODEL, null);
    }

    LLMClient(String url, String model, String apiKey) {
        this.endpoint = URI.create(Objects.requireNonNull(url, "url"));
        this.model = Objects.requireNonNull(model, "model");
        this.reasoningEffect = DEFAULT_REASONING_EFFORT;
        this.apiKey = apiKey;
        this.timeout = DEFAULT_TIMEOUT;
        this.httpClient = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(Duration.ofSeconds(10))
                .build();
    }

    public String generate(String userPrompt) {
        return generate(null, userPrompt);
    }

    public String generate(String systemPrompt, String userPrompt) {
        Objects.requireNonNull(userPrompt, "userPrompt");
        try {
            List<Message> messages = new ArrayList<>(2);
            if (systemPrompt != null && !systemPrompt.isBlank()) {
                messages.add(new Message("system", systemPrompt));
            }
            messages.add(new Message("user", userPrompt));

            String body = GSON.toJson(new ChatRequest(model, messages, reasoningEffect));
            HttpRequest.Builder reqBuilder = HttpRequest.newBuilder(endpoint)
                    .timeout(timeout)
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(body));
            if (apiKey != null) {
                reqBuilder.header("Authorization", "Bearer " + apiKey);
            }

            HttpResponse<String> response = httpClient.send(reqBuilder.build(), HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() < 200 || response.statusCode() >= 300) {
                throw new RuntimeException("LLM REST API returned status " + response.statusCode() + ": " + response.body());
            }
            return extractContent(response.body());
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new RuntimeException("Failed to call LLM REST API (" + endpoint + "): " + e.getMessage(), e);
        }
    }

    static String extractContent(String responseBody) {
        JsonObject root = GSON.fromJson(responseBody, JsonObject.class);
        if (root == null) {
            throw new RuntimeException("Empty JSON response from LLM REST API");
        }
        if (root.has("error") && !root.get("error").isJsonNull()) {
            throw new RuntimeException("LLM REST API error: " + root.get("error"));
        }
        JsonArray choices = root.getAsJsonArray("choices");
        if (choices == null || choices.isEmpty()) {
            throw new RuntimeException("LLM REST API response has no choices: " + responseBody);
        }
        JsonObject first = choices.get(0).getAsJsonObject();
        JsonObject message = first.getAsJsonObject("message");
        if (message == null || !message.has("content") || message.get("content").isJsonNull()) {
            throw new RuntimeException("LLM REST API response choice has no message.content: " + responseBody);
        }
        return message.get("content").getAsString();
    }

    private record Message(String role, String content) {
    }

    private record ChatRequest(String model, List<Message> messages, String reasoning_effort) {
    }
}
