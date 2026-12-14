package org.alex73.belvoice.ttscorpus.corpus_llm;

import org.alex73.belvoice.ttscorpus.corpus_llm.DictionaryBuilder;
import org.alex73.belvoice.ttscorpus.corpus_llm.GrammarWordLoader;
import org.alex73.belvoice.ttscorpus.g2p.G2PDirect;
import org.alex73.grammardb.GrammarDB2;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Set;

/**
 * Падрыхтоўчы этап модуля 2: кропка ўваходу для пабудовы слоўніка фанетычных і графемных метрык з GrammarDB.
 * <p>
 * Як працуе праграма:
 * 1. Чытае ўнікальныя словаформы з базы GrammarDB2 (каталог {@code <grammardb-dir>}).
 * 2. Пры неабходнасці абмяжоўвае колькасць слоў параметрам {@code <limitWords>}.
 * 3. Перадае словы ў {@link DictionaryBuilder}, які:
 *    - транскрыбуе асобныя словы і пары слоў на стыках праз BelG2P ({@link G2PDirect});
 *    - захоўвае асноўны слоўнік у {@code <dictionary.tsv>};
 *    - побач стварае {@code grammardb.txt} (усе словы для праверкі BelG2P),
 *      {@code clusters_letters.tsv} і {@code clusters_tokens.tsv} (кластэры стыкаў для аналізу BelG2P),
 *      а таксама матрыцы {@code diphone_combinations.tsv} і {@code diphone_boundary_combinations.tsv}.
 * <p>
 * Usage: DictionaryMain &lt;grammardb-dir&gt; &lt;dictionary.tsv&gt; &lt;pairsPerCombination&gt; &lt;maxPairs&gt; &lt;limitWords&gt;
 */
public class DictionaryMain {
    static void main(String[] args) throws Exception {
        if (args.length != 5) {
            System.err.println("Usage: DictionaryMain <grammardb-dir> <dictionary.tsv> <pairsPerCombination> <maxPairs> <limitWords>");
            System.err.println("  <grammardb-dir>        Шлях да каталога GrammarDB2");
            System.err.println("  <dictionary.tsv>       Шлях да выніковага TSV-файла слоўніка");
            System.err.println("  <pairsPerCombination>  Колькасць пар слоў на камбінацыю фанем (1..1000000)");
            // Колькасць пар слоў на камбінацыю фанем (pairsPerCombination):
            // Для кожнай камбінацыі фанем на стыку двух слоў (канцавая фанема першага слова + пачатковая фанема другога)
            // выбіраецца не больш за гэтую колькасць пар слоў (калі магчымых пар больш — выпадковым чынам, інакш — усе).
            System.err.println("  <maxPairs>             Максімальная агульная колькасць пар у слоўніку (<= 0 — без абмежавання)");
            // Максімальная агульная колькасць пар у слоўніку (maxPairs):
            // Глабальнае абмежаванне на агульную колькасць пар слоў, якія будуць запісаны ў выніковы TSV-файл
            // па ўсіх камбінацыях фанем (<= 0 — без абмежавання).
            System.err.println("  <limitWords>           Максімальная колькасць слоў з GrammarDB (<= 0 — без абмежавання)");
            System.exit(1);
        }
        String dbDir = args[0];
        Path file = Path.of(args[1]);
        int pairsPerCombination;
        long maxPairs;
        int limitWords;
        pairsPerCombination = Integer.parseInt(args[2]);
        if (pairsPerCombination < 1 || pairsPerCombination > 1_000_000) {
            System.err.println("pairsPerCombination must be between 1 and 1_000_000");
            System.exit(1);
        }
        maxPairs = Long.parseLong(args[3]);
        limitWords = Integer.parseInt(args[4]);

        GrammarDB2 db = GrammarDB2.initializeFromDir(dbDir);
        Set<String> words = GrammarWordLoader.load(db);
        var list = new ArrayList<>(words);
        if (limitWords > 0 && list.size() > limitWords) {
            list = new ArrayList<>(list.subList(0, limitWords));
        }

        new DictionaryBuilder(new G2PDirect(), pairsPerCombination, maxPairs).build(list, file);

        System.err.println("Dictionary built successfully.");
    }
}
