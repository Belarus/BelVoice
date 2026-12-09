package org.alex73.belvoice.ttscorpus.model;

import java.util.List;

public record G2PResult(String normalizedText, String transcription, List<String> rules) {
}
