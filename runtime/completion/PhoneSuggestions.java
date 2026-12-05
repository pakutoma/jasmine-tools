package net.pakutoma.jasmine.completion;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import kotlin.jvm.functions.Function2;
import kotlin.Unit;
import net.pakutoma.jasmine.converter.jasmine_conversion.JasmineConversionDraftConverter;
import net.pakutoma.jasmine.converter.jasmine_conversion.LightGbmModel;
import net.pakutoma.jasmine.converter.jasmine_conversion.JasmineConversionDraftConverter.ConversionPath;
import net.pakutoma.jasmine.converter.jasmine_conversion.JasmineConversionDraftConverter.Word;

/** Adapts the phone converter's N-best and the system dictionary to the shared candidate strip. */
public final class PhoneSuggestions {
    public static final class DictionaryHit {
        public final String surface, reading;
        public final int cost;
        public DictionaryHit(String surface, String reading, int cost) {
            this.surface=surface; this.reading=reading; this.cost=cost;
        }
    }

    private final JasmineConversionDraftConverter converter;
    private final Function2<Integer,Integer,Integer> connection;
    private final LightGbmModel baseModel;

    public PhoneSuggestions(JasmineConversionDraftConverter converter, Function2<Integer,Integer,Integer> connection) {
        this(converter,connection,null);
    }

    public PhoneSuggestions(JasmineConversionDraftConverter converter, Function2<Integer,Integer,Integer> connection,
                            LightGbmModel baseModel) {
        this.converter=converter;
        this.connection=connection;
        this.baseModel=baseModel;
    }

    public List<ConversionPath> exactPaths(String left, String reading, List<Word> lattice) {
        return converter.convertNBest(left,reading,lattice,connection,4,null);
    }

    /** The smallest local winner/runner-up tree-score gap on the greedy path.
     * The converter's public trace exposes the feature rows before surface deduplication. */
    public static final class DecisionMargin implements Function2<Integer, double[][], Unit> {
        private final LightGbmModel model;
        private double minimum = Double.POSITIVE_INFINITY;

        public DecisionMargin(LightGbmModel model) { this.model = model; }

        public Unit invoke(Integer position, double[][] rows) {
            if (rows.length >= 2) {
                double best = Double.NEGATIVE_INFINITY, second = Double.NEGATIVE_INFINITY;
                for (double[] row : rows) {
                    double value = model.rawScore(row);
                    if (value > best) { second = best; best = value; }
                    else if (value > second) second = value;
                }
                minimum = Math.min(minimum, best - second);
            }
            return Unit.INSTANCE;
        }

        public Double value() { return Double.isFinite(minimum) ? minimum : null; }
    }

    public List<ConversionPath> exactPaths(String left, String reading, List<Word> lattice, DecisionMargin trace) {
        return converter.convertNBest(left,reading,lattice,connection,4,trace);
    }

    public List<CompletionRanking.Candidate> candidates(List<ConversionPath> exact, List<DictionaryHit> hits) {
        var pool=new LinkedHashMap<String,CompletionRanking.Candidate>();
        for (var path:exact) {
            if (pool.containsKey(path.getSurface())) continue;
            var c=new CompletionRanking.Candidate(path.getSurface());
            pool.put(c.surface,c);
            c.exact=pool.size();
            int previous=0, cost=0;
            for (Word word:path.getWords()) {
                cost+=connection.invoke(previous,word.getLid())+word.getCost();
                previous=word.getRid();
            }
            c.exactCost=cost+connection.invoke(previous,0);
        }
        int rank=0;
        for (DictionaryHit hit:hits) {
            var c=pool.computeIfAbsent(hit.surface,CompletionRanking.Candidate::new);
            c.readings.add(hit.reading);
            if(c.completion==0) {
                c.completion=++rank;
                c.cost=hit.cost;
                c.reading=hit.reading;
            }
        }
        return new ArrayList<>(pool.values());
    }

    public List<CompletionRanking.Ranked> suggest(CompletionRanking ranking,String left,String reading,
                                                  List<Word> lattice,List<DictionaryHit> hits) {
        if(ranking.requiresDecisionMargin() && baseModel==null)
            throw new IllegalStateException("the selected ranker needs the base converter model");
        DecisionMargin margin=ranking.requiresDecisionMargin()?new DecisionMargin(baseModel):null;
        var pool=candidates(exactPaths(left,reading,lattice,margin),hits);
        if(margin!=null && !pool.isEmpty() && pool.get(0).exact==1) pool.get(0).baseDecisionMargin=margin.value();
        return ranking.rank(left,reading,pool);
    }
}
