package org.alex73.belvoice.ttscorpus.g2p;

import com.google.gson.Gson;
import org.alex73.belvoice.ttscorpus.model.G2PResult;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.ArrayList;
import java.util.List;

/**
 * Thread-safe client for G2P HTTP service.
 */
public class G2PBelVoiceClient {
    private static final URI ENDPOINT = URI.create("http://127.0.0.1:8000/tasks/run-sync");
    private static final Gson GSON = new Gson();

    private final HttpClient httpClient;

    public G2PBelVoiceClient() {
        this.httpClient = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .build();
    }

    public G2PResult transcribe(String text) {
        try {
            String body = GSON.toJson(new G2PRequest("G2P", text));
            HttpRequest request = HttpRequest.newBuilder(ENDPOINT)
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(body))
                    .build();
            HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() < 200 || response.statusCode() >= 300) {
                throw new RuntimeException("G2P service returned status " + response.statusCode() + ": " + response.body());
            }
            return GSON.fromJson(response.body(), G2PResult.class);
        } catch (Exception e) {
            throw new RuntimeException("Failed to transcribe text: " + text + " (" + e.getMessage() + ")", e);
        }
    }

    public List<String> splitParagraphs(List<String> paragraphs) {
        try {
            String body = GSON.toJson(new G2PSplitRequest("ParagraphsSplit", paragraphs));
            HttpRequest request = HttpRequest.newBuilder(ENDPOINT)
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(body))
                    .build();
            HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() < 200 || response.statusCode() >= 300) {
                throw new RuntimeException("G2P service returned status " + response.statusCode() + ": " + response.body());
            }
            String bodyStr = response.body();
            String[][] r = GSON.fromJson(bodyStr, String[][].class);
            List<String> result = new ArrayList<>();
            for (String[] arr : r) {
                for (String s : arr) {
                    if (s.isBlank()) {
                        continue;
                    }
                    result.add(s);
                }
            }
            return result;
        } catch (Exception e) {
            throw new RuntimeException("Failed to split paragraphs: " + paragraphs + " (" + e.getMessage() + ")", e);
        }
    }

    private record G2PRequest(String pipeline, String text) {
    }

    private record G2PSplitRequest(String pipeline, List<String> text) {
    }
}
