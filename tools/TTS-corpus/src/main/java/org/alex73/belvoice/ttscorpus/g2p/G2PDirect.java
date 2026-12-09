package org.alex73.belvoice.ttscorpus.g2p;

import org.alex73.belvoice.ttscorpus.model.G2PResult;
import org.alex73.fanetyka.impl.Fanetyka3;
import org.alex73.fanetyka.impl.FanetykaConfig;
import org.alex73.fanetyka.impl.str.ToStringIPA;

import java.util.Arrays;

/**
 * Thread-safe wrapper over BelG2P: new Fanetyka3 is created for each call.
 */
public class G2PDirect {
    private static final ToStringIPA HUK2STR = new ToStringIPA();

    private final FanetykaConfig config;

    public G2PDirect() throws Exception {
        this.config = new FanetykaConfig();
    }

    public G2PResult transcribe(String text) {
        try {
            Fanetyka3 f = new Fanetyka3(config);
            f.calcFanetyka(Arrays.asList(text.split(" ")));
            String transcription = f.toString(HUK2STR);
            return new G2PResult("", transcription, f.logPhenomenon.processedRules);
        } catch (Exception e) {
            throw new RuntimeException("Failed to transcribe words: " + text, e);
        }
    }
}
