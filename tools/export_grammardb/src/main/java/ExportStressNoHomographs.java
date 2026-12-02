import org.alex73.grammardb.StressUtils;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.text.Collator;
import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Чытае граматычную базу і робіць першы крок для стварэння stresses-nohomographs.dawg2 з спісам націскаў, для якіх няма аманіміі.
 * <p>
 * Гэты клас запісвае stresses-nohomographs.tsv, які потым трэба сканвертаваць праз ExportStressNoHomographs2.py у stresses-nohomographs.dawg2.
 */
public class ExportStressNoHomographs {
    public static void main(String[] args) throws Exception {

        Map<String, Set<String>> stressMap = new HashMap<>();
        Path dbOutput = Path.of("tools/export_grammardb2/stresses-nohomographs.tsv");

        GrammarDBStressReader reader = new GrammarDBStressReader("/home/alex/gits/GrammarDB/data");
        Map<String, String> singleStressMap = reader.getNoHomographs();

        Pattern reNienacisknyja = Pattern.compile("[A-Z]/(.+)");
        try (var in = ExportStressNoHomographs.class.getResourceAsStream("/nienacisknyja.txt");
             var br = new BufferedReader(new InputStreamReader(Objects.requireNonNull(in, "nienacisknyja.txt not found"), StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) {
                line = line.replaceAll("#.*", "").trim();
                if (line.isEmpty()) {
                    continue;
                }
                Matcher m = reNienacisknyja.matcher(line);
                if (!m.matches()) {
                    throw new IllegalArgumentException("Invalid line in nienacisknyja.txt: " + line);
                }
                singleStressMap.remove(m.group(1));
            }
        }

        ThreadLocal<Collator> BE_THREAD_LOCAL = ThreadLocal.withInitial(() -> Collator.getInstance(Locale.forLanguageTag("be")));

        IO.println("Sorting...");
        List<String> lines = singleStressMap.entrySet().parallelStream()
                .map(e -> e.getKey() + "\t" + StressUtils.getStressFromStart(e.getValue()))
                .sorted((a, b) -> BE_THREAD_LOCAL.get().compare(a, b))
                .toList();

        IO.println("Writing...");
        Files.write(dbOutput, lines, StandardCharsets.UTF_8);
        IO.println("Successfully wrote " + lines.size() + " stress entries to " + dbOutput.toAbsolutePath());
    }
}
