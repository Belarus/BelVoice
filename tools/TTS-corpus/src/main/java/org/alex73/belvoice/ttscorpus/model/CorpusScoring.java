package org.alex73.belvoice.ttscorpus.model;

import org.alex73.belvoice.ttscorpus.g2p.FeatureExtractor;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

/**
 * Агульны разлік вагі фанетычных і тэкставых прыкмет, а таксама карыснасці сказаў
 * па прагным алгарытме з кубічным змяншэннем вагі пры паўторах у корпусе.
 * <p>
 * Клас аб'ядноўвае агульную логіку падліку прыкмет і іх ваг для двух модуляў стварэння корпуса:
 * <ul>
 *     <li>{@code CreateCorpusFromTexts} — прагны адбор сказаў з гатовых TSV-файлаў;</li>
 *     <li>{@code CreateCorpusFromLLM} — ітэратыўная генерацыя сказаў праз LLM пад рэдкія дыфоны.</li>
 * </ul>
 * <p>
 * Агульны жыццёвы цыкл працы з класам складаецца з наступных фаз:
 * <ol>
 *     <li><b>Ініцыялізацыя і чытанне існуючага корпуса</b> — стварэнне {@code CorpusScoring},
 *     чытанне ўжо існуючага выніковага файла корпуса (калі ён ёсць), рэгістрацыя прыкмет
 *     і назапашванне іх колькасцяў у {@code corpusFeatureCounts}, вывад пачатковай статыстыкі.</li>
 *     <li><b>Чытанне ўваходных файлаў / падрыхтоўка кандыдатаў</b> — у {@code CreateCorpusFromTexts}
 *     падчас струменевага чытання ўсіх {@code .tsv} файлаў кожны радок пераўтвараецца ў кандыдата
 *     з кампактным масівам {@code int[] featureIds} праз {@link #getFeatureRegistry()}.</li>
 *     <li><b>Пачатковае ацэньванне і прагны адбор (або цыкл LLM)</b> — вылічэнне карыснасці
 *     кандыдатаў (ці вагі мэтавых дыфонаў для LLM), выбар найлепшага сказа, даданне яго прыкмет
 *     у агульны лічыльнік корпуса і паўторнае пераацэньванне наступных кандыдатаў.</li>
 *     <li><b>Завяршэнне і справаздача</b> — пераўтварэнне масіва лічыльнікаў у мапу
 *     для вываду выніковай статыстыкі корпуса.</li>
 * </ol>
 */
public final class CorpusScoring {
    /**
     * Базавыя вагі розных тыпаў прыкмет.
     * Толькі тыпы прыкмет, пералічаныя ў гэтай мапе, вымаюцца з тэксту/транскрыпцыі
     * і ўлічваюцца пры разліку карыснасці сказа.
     * <p>
     * <b>Фаза выкарыстання:</b>
     * <ul>
     *     <li><b>Чытанне файлаў і падрыхтоўка кандыдатаў / абнаўленне лічыльнікаў:</b>
     *     метад {@code FeatureExtractor.extractFeatures(SentenceData)} правярае наяўнасць
     *     кожнага тыпу прыкметы ў {@code FEATURE_WEIGHTS}, каб не траціць час на выманне
     *     неактыўных тыпаў (напрыклад, дыграфаў, трыграфаў, пунктуацыі або фанетычных правіл).</li>
     *     <li><b>Ацэньванне прыкмет і адбор:</b> метад {@link #calculateFeatureWeight(FeatureType, int)}
     *     і {@link #calculateFeatureWeight(Feature, int[])} бяруць адсюль пачатковую вагу прыкметы
     *     пры яе першым з'яўленні ў корпусе.</li>
     * </ul>
     */
    public static final Map<FeatureType, Double> FEATURE_WEIGHTS = Map.of(
            FeatureType.DIPHONE, 100.0,
            FeatureType.TRIPHONE, 10.0
    );

    /**
     * Патокабяспечны рэестр, які супастаўляе кожную ўнікальную прыкмету {@link Feature}
     * з кампактным цэлалікавым ідэнтыфікатарам {@code int} (індэксам у масівах лічыльнікаў).
     * Выкарыстанне {@code int[]} замест {@code Map<Feature, Integer>} дазваляе істотна паскорыць
     * разлік ваг і зэканоміць памяць пры мільёнах радкоў-кандыдатаў.
     */
    private final FeatureRegistry registry = new FeatureRegistry();

    /**
     * Вяртае агульны рэестр прыкмет {@link FeatureRegistry}, прывязаны да гэтага экзэмпляра падліку.
     * <p>
     * <b>Калі і на якой фазе выклікаецца:</b>
     * <ul>
     *     <li><b>Фаза ініцыялізацыі (пасля чытання існуючага выніковага корпуса):</b>
     *     у канструктары {@code CreateCorpusFromTexts} і ў {@code CreateCorpusFromLLM.loadExistingCorpus()}
     *     выклікаецца {@code size()}, каб стварыць пачатковы масіў {@code corpusFeatureCounts} патрэбнага памеру.</li>
     *     <li><b>Фаза чытання існуючых або ўваходных файлаў (падрыхтоўка кандыдатаў):</b>
     *     у {@code CreateCorpusFromTexts.createCandidate(...)} падчас паралельнай апрацоўкі радкоў
     *     існуючага файла або струменевага чытання ўсіх {@code .tsv} файлаў з {@code inputDir}
     *     выклікаецца {@code getOrCreateId(feature)}, каб закадаваць усе прыкметы сказа ў {@code int[] featureIds}.</li>
     *     <li><b>Фаза падрыхтоўкі тэставых даных:</b> у {@code CreateCorpusFromTexts.createCandidate(int, Set)}
     *     і ў {@code CreateCorpusTest} для рэгістрацыі тэставых прыкмет.</li>
     * </ul>
     *
     * @return рэестр прыкмет для кадзіравання і дэкадзіравання {@link Feature}
     */
    public FeatureRegistry getFeatureRegistry() {
        return registry;
    }

    /**
     * Павялічвае лічыльнік канкрэтнай прыкметы ў масіве {@code counts} на велічыню {@code delta}.
     * Калі ідэнтыфікатар {@code featureId} выходзіць за межы бягучага масіва,
     * масіў аўтаматычна пашыраецца з запасам (мінімум у 2 разы або да {@code featureId + 1}).
     * <p>
     * <b>Калі і на якой фазе выклікаецца:</b>
     * <ul>
     *     <li><b>Фаза чытання існуючага корпуса і фаза дадання выбраных сказаў:</b>
     *     выклікаецца ўнутрана з {@link #addSentenceFeatures(int[], SentenceData)} для кожнай прыкметы сказа.</li>
     *     <li><b>Фаза прагнага адбору ў памяці (без спасылкі на файл, у асноўным у тэстах):</b>
     *     выклікаецца непасрэдна з {@code CreateCorpusFromTexts.selectFromQueue(...)}
     *     для кожнага {@code featureId} выбранага кандыдата (з {@code delta = 1}),
     *     калі кандыдат не прывязаны да файла на дыску ({@code fileId < 0}).</li>
     * </ul>
     *
     * @param counts    бягучы масіў колькасцяў прыкмет, дзе індэкс — гэта {@code featureId}
     * @param featureId цэлалікавы ідэнтыфікатар прыкметы з {@link FeatureRegistry}
     * @param delta     колькасць уваходжанняў прыкметы, якую трэба дадаць
     * @return той жа або новы (пашыраны) масіў лічыльнікаў
     */
    public static int[] addFeatureCount(int[] counts, int featureId, int delta) {
        if (featureId >= counts.length) {
            int newSize = Math.max(featureId + 1, Math.max(16, counts.length * 2));
            counts = Arrays.copyOf(counts, newSize);
        }
        counts[featureId] += delta;
        return counts;
    }

    /**
     * Вымае ўсе актыўныя прыкметы са сказа {@code row} праз {@link FeatureExtractor#extractFeatures(SentenceData)},
     * рэгіструе іх у {@link #registry} і дадае іх колькасці ў масіў {@code counts}.
     * Пры неабходнасці вяртае новы пашыраны масіў.
     * <p>
     * <b>Калі і на якой фазе выклікаецца:</b>
     * <ul>
     *     <li><b>Фаза чытання існуючага выніковага файла корпуса (ініцыялізацыя):</b>
     *     у канструктары {@code CreateCorpusFromTexts} і ў {@code CreateCorpusFromLLM.loadExistingCorpus()}
     *     выклікаецца для кожнага ўжо наяўнага ў файле сказа, каб пабудаваць пачатковы профіль корпуса
     *     перад чытаннем новых кандыдатаў або генерацыяй праз LLM.</li>
     *     <li><b>Фаза прагнага адбору сказаў з тэкстаў:</b>
     *     у {@code CreateCorpusFromTexts.selectFromQueue(...)} адразу пасля таго, як чарговы найлепшы
     *     кандыдат адабраны; поўны радок сказа дачытваецца з дыска па байтавым зруху
     *     ({@code SentenceData.readTsvLineAt}) і яго прыкметы дадаюцца ў {@code corpusFeatureCounts},
     *     каб на наступных кроках улічваць абноўленую частату.</li>
     *     <li><b>Фаза ацэнкі варыянтаў LLM (сімуляцыя ў памяці):</b>
     *     у {@code CreateCorpusFromLLM.evaluateVariant(...)} выклікаецца на часовай копіі {@code simCounts}
     *     пасля кожнага праверанага праз G2P сказа ў адным адказе LLM, каб ацаніць сумарны прырост карыснасці
     *     ўсяго пакета сказаў з улікам іх узаемнага перакрыцця.</li>
     *     <li><b>Фаза фіксацыі прынятых сказаў LLM:</b>
     *     у {@code CreateCorpusFromLLM.generateCorpus(...)} пасля канчатковага прыняцця сказа
     *     з найлепшага варыянта для абнаўлення рэальнага стану {@code corpusFeatureCounts}.</li>
     * </ul>
     *
     * @param counts масіў лічыльнікаў прыкмет корпуса (або часовая копія для сімуляцыі)
     * @param row    даныя сказа (тэкст, транскрыпцыя, фанетычныя правілы)
     * @return абноўлены (пры патрэбе пашыраны) масіў лічыльнікаў
     */
    public int[] addSentenceFeatures(int[] counts, SentenceData row) {
        for (Map.Entry<Feature, Integer> entry : FeatureExtractor.extractFeatures(row).entrySet()) {
            int id = registry.getOrCreateId(entry.getKey());
            counts = addFeatureCount(counts, id, entry.getValue());
        }
        return counts;
    }

    /**
     * Пераўтварае кампактны масіў лічыльнікаў {@code counts} (індэксаваны па {@code featureId})
     * у чалавекачытэльную мапу {@code Map<Feature, Integer>}, адкідваючы прыкметы з нулявой колькасцю.
     * <p>
     * <b>Калі і на якой фазе выклікаецца:</b>
     * <ul>
     *     <li><b>Фаза пасля чытання існуючага корпуса (пачатковая статыстыка):</b>
     *     у канструктары {@code CreateCorpusFromTexts} і ў {@code CreateCorpusFromLLM.loadExistingCorpus()}
     *     для перадачы статыстыкі прыкмет у {@code CorpusStatistics.printCorpusStats("пачатак, з ...", ...)}.</li>
     *     <li><b>Фінальная фаза пасля завяршэння адбору/генерацыі і запісу файла:</b>
     *     у канцы {@code CreateCorpusFromTexts.generateCorpus(...)} і {@code CreateCorpusFromLLM.generateCorpus(...)}
     *     для вываду выніковай статыстыкі корпуса ў {@code CorpusStatistics.printCorpusStats("канец працы", ...)}.</li>
     * </ul>
     *
     * @param counts масіў колькасцяў прыкмет корпуса
     * @return мапа толькі з тымі прыкметамі, якія сустракаюцца ў корпусе хаця б адзін раз
     */
    public Map<Feature, Integer> buildFeatureCountsMap(int[] counts) {
        Map<Feature, Integer> map = new HashMap<>();
        for (int id = 0; id < counts.length; id++) {
            int count = counts[id];
            if (count > 0) {
                map.put(registry.getFeature(id), count);
            }
        }
        return map;
    }

    /**
     * Унутраны разлік бягучай маржынальнай вагі адной прыкметы зададзенага тыпу:
     * {@code baseWeight / ((1 + count) * (1 + count) * (1 + count))}.
     * Чым часцей прыкмета ўжо сустракаецца ў корпусе ({@code count}), тым хутчэй
     * падае яе вага па кубічным законе (1, 1/8, 1/27, 1/64, ...).
     * <p>
     * <b>Калі і на якой фазе выклікаецца:</b>
     * выклікаецца ўнутрана на фазах ранжыравання дыфонаў для LLM і ацэньвання кандыдатаў
     * праз {@link #calculateFeatureWeight(Feature, int[])} і {@link #calculateTotalWeight(int[], int[])}.
     */
    private double calculateFeatureWeight(FeatureType type, int count) {
        double baseWeight = FEATURE_WEIGHTS.getOrDefault(type, 0.0);
        if (baseWeight <= 0.0) {
            return 0.0;
        }
        long denom = (long) (1 + count) * (1 + count) * (1 + count);
        return baseWeight / denom;
    }

    /**
     * Вылічвае бягучую вагу адной прыкметы з улікам кубічнага змяншэння:
     * {@code baseWeight / ((1 + count) * (1 + count) * (1 + count))}, дзе {@code count} — колькасць уваходжанняў прыкметы ў корпусе.
     * Калі тып прыкметы адсутнічае ў {@link #FEATURE_WEIGHTS}, адразу вяртае {@code 0.0}
     * без рэгістрацыі прыкметы ў рэестры.
     * <p>
     * <b>Калі і на якой фазе выклікаецца:</b>
     * <ul>
     *     <li><b>Фаза выбару мэтавых дыфонаў перад запытам да LLM:</b>
     *     у {@code CreateCorpusFromLLM.selectTargets()} выклікаецца на кожным кроку генерацыі
     *     для кожнага дыфона са слоўніка (як у межах аднаго слова, так і на стыку слоў),
     *     каб знайсці 10–20 дыфонаў з найбольшай бягучай вагай (г.зн. найменш пакрытых у корпусе)
     *     і сфармаваць падказку (prompt) для LLM.</li>
     * </ul>
     *
     * @param feature             прыкмета (напрыклад, канкрэтны дыфон)
     * @param corpusFeatureCounts бягучы масіў колькасцяў прыкмет у корпусе
     * @return бягучая вага прыкметы або {@code 0.0}, калі тып прыкметы не ўлічваецца
     */
    public double calculateFeatureWeight(Feature feature, int[] corpusFeatureCounts) {
        if (FEATURE_WEIGHTS.getOrDefault(feature.type(), 0.0) <= 0.0) {
            return 0.0;
        }
        int id = registry.getOrCreateId(feature);
        int count = (id < corpusFeatureCounts.length) ? corpusFeatureCounts[id] : 0;
        return calculateFeatureWeight(feature.type(), count);
    }

    /**
     * Сумарная карыснасць усіх унікальных прыкмет сказа (без нармалізацыі на колькасць слоў).
     * Кожная прыкмета з {@code candidateFeatureIds} улічваецца адзін раз з яе бягучай вагай
     * адносна {@code corpusFeatureCounts}.
     * <p>
     * <b>Калі і на якой фазе выклікаецца:</b>
     * <ul>
     *     <li><b>Фаза ацэнкі згенераваных LLM сказаў:</b>
     *     у {@code CreateCorpusFromLLM.evaluateVariant(...)} выклікаецца для кожнага сказа
     *     з адказу LLM (пасля G2P-транскрыпцыі) адносна сімуляцыйных лічыльнікаў {@code simCounts},
     *     каб адкінуць бескарысныя сказы ({@code marginalGain <= 0}) і падлічыць агульны прырост
     *     ({@code totalGain}) для параўнання некалькіх варыянтаў адказу LLM.</li>
     *     <li><b>Фаза пабудовы чаргі і прагнага адбору:</b>
     *     выклікаецца ўнутрана з {@link #calculateScore(int[], int, int[])} як лічнік формулы score.</li>
     * </ul>
     *
     * @param candidateFeatureIds масіў ідэнтыфікатараў унікальных прыкмет сказа-кандыдата
     * @param corpusFeatureCounts бягучы (або сімуляцыйны) масіў колькасцяў прыкмет у корпусе
     * @return сума бягучых ваг усіх прыкмет кандыдата
     */
    public double calculateTotalWeight(int[] candidateFeatureIds, int[] corpusFeatureCounts) {
        double totalWeight = 0.0;
        for (int id : candidateFeatureIds) {
            FeatureType type = registry.getFeature(id).type();
            int count = (id < corpusFeatureCounts.length) ? corpusFeatureCounts[id] : 0;
            totalWeight += calculateFeatureWeight(type, count);
        }
        return totalWeight;
    }

    /**
     * Вылічвае нармалізаваную карыснасць (score) сказа-кандыдата з улікам кубічнага
     * змяншэння вагі і дзяленнем на агульную колькасць слоў у сказе:
     * {@code calculateTotalWeight(...) / wordsCount}.
     * Нармалізацыя на {@code wordsCount} не дазваляе прагнаму алгарытму аддаваць перавагу
     * занадта доўгім сказам толькі за кошт іх даўжыні — перавага аддаецца сказам
     * з найбольшай шчыльнасцю новых і рэдкіх фанетычных прыкмет на адно слова.
     * <p>
     * <b>Калі і на якой фазе выклікаецца:</b>
     * <ul>
     *     <li><b>Фаза пачатковай ацэнкі пасля чытання ўсіх уваходных {@code .tsv} файлаў:</b>
     *     у {@code CreateCorpusFromTexts.buildCandidateQueue(...)} выклікаецца паралельна для кожнага
     *     прачытанага кандыдата, каб пабудаваць прыярытэтную чаргу ({@code PriorityQueue}) перад адборам.</li>
     *     <li><b>Фаза прагнага адбору (Lazy Greedy):</b>
     *     у {@code CreateCorpusFromTexts.selectFromQueue(...)} выклікаецца для верхняга кандыдата
     *     з чаргі, каб пералічыць яго актуальны {@code score} з улікам ужо адабраных сказаў;
     *     калі {@code currentScore} стаў меншым за наступны элемент у чарзе, кандыдат вяртаецца ў чаргу.</li>
     *     <li><b>Фаза дадання сказаў з найлепшага варыянта LLM:</b>
     *     у {@code CreateCorpusFromLLM.generateCorpus(...)} выклікаецца для кожнага сказа з {@code bestVariant}
     *     непасрэдна перад даданнем у корпус, каб праверыць актуальную карыснасць ({@code > 0})
     *     і зафіксаваць першы/апошні {@code score} для выніковай справаздачы.</li>
     *     <li><b>Фаза тэставання:</b> выклікаецца праз перагрузку {@link #calculateScore(int[], int, Map)}.</li>
     * </ul>
     *
     * @param candidateFeatureIds масіў ідэнтыфікатараў унікальных прыкмет сказа
     * @param wordsCount          колькасць слоў у сказе (калі {@code <= 0}, вяртае {@code 0.0})
     * @param corpusFeatureCounts бягучы масіў колькасцяў прыкмет у корпусе
     * @return карыснасць сказа на адно слова
     */
    public double calculateScore(int[] candidateFeatureIds,
                                 int wordsCount,
                                 int[] corpusFeatureCounts) {
        if (wordsCount <= 0) {
            return 0.0;
        }
        return calculateTotalWeight(candidateFeatureIds, corpusFeatureCounts) / wordsCount;
    }

    /**
     * Вылічвае карыснасць (score) кандыдата па мапе колькасцяў прыкмет.
     * Спрашчаная перагрузка для юніт-тэстаў, якая канвертуе {@code Map<Feature, Integer>}
     * у часовы масіў {@code int[]} і дэлегуе разлік у {@link #calculateScore(int[], int, int[])}.
     * <p>
     * <b>Калі і на якой фазе выклікаецца:</b>
     * <ul>
     *     <li><b>Фаза модульнага тэставання (не выкарыстоўваецца ў асноўным пайплайне стварэння корпуса):</b>
     *     выклікаецца праз {@code CreateCorpusFromTexts.calculateScore(Candidate, Map)}
     *     у тэстах класа {@code CreateCorpusTest} для праверкі формулы кубічнага змяншэння вагі
     *     і нармалізацыі на колькасць слоў.</li>
     * </ul>
     *
     * @param candidateFeatureIds масіў ідэнтыфікатараў унікальных прыкмет кандыдата
     * @param wordsCount          колькасць слоў у сказе
     * @param corpusFeatureCounts мапа колькасцяў прыкмет у тэставым корпусе
     * @return карыснасць сказа на адно слова
     */
    public double calculateScore(int[] candidateFeatureIds,
                                 int wordsCount,
                                 Map<Feature, Integer> corpusFeatureCounts) {
        if (wordsCount <= 0) {
            return 0.0;
        }
        int[] countArray = new int[registry.size()];
        for (Map.Entry<Feature, Integer> entry : corpusFeatureCounts.entrySet()) {
            int id = registry.getOrCreateId(entry.getKey());
            if (id >= countArray.length) {
                countArray = Arrays.copyOf(countArray, id + 1);
            }
            countArray[id] = entry.getValue();
        }
        return calculateScore(candidateFeatureIds, wordsCount, countArray);
    }
}
