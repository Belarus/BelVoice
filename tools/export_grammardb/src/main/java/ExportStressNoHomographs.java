import org.alex73.grammardb.StressUtils;

/**
 * Чытае граматычную базу і робіць першы крок для стварэння stresses-nohomographs.dawg2 з спісам націскаў, для якіх няма аманіміі.
 * <p>
 * Гэты клас запісвае stresses-nohomographs.tsv, які потым трэба сканвертаваць праз ExportStressNoHomographs2.py у stresses-nohomographs.dawg2.
 */
void main() throws Exception {
    Map<String, Set<String>> stressMap = new HashMap<>();
    Path dbOutput = Path.of("tools/export_grammardb2/stresses-nohomographs.tsv");

    GrammarDBStressReader reader = new GrammarDBStressReader("/home/alex/gits/GrammarDB/data");
    Map<String, String> singleStressMap = reader.getNoHomographs();

    ThreadLocal<Collator> BE_THREAD_LOCAL = ThreadLocal.withInitial(() -> Collator.getInstance(Locale.forLanguageTag("be")));

    IO.println("Sorting...");
    List<String> lines =  singleStressMap.entrySet().parallelStream()
            .map(e -> e.getKey() + "\t" + StressUtils.getStressFromStart(e.getValue()))
            .sorted((a, b) -> BE_THREAD_LOCAL.get().compare(a, b))
            .toList();


    IO.println("Writing...");
    Files.write(dbOutput, lines, StandardCharsets.UTF_8);
    IO.println("Successfully wrote " + lines.size() + " stress entries to " + dbOutput.toAbsolutePath());
}
