package net.pakutoma.jasmine.completion;

import java.util.*;
import net.pakutoma.jasmine.converter.jasmine_conversion.JasmineConversionTables;
import net.pakutoma.jasmine.converter.jasmine_conversion.JasmineConversionDraftConverter;
import net.pakutoma.jasmine.converter.jasmine_conversion.LightGbmModel;

/** Ranks a deduplicated exact/completion pool. Scope one instance to one input session. */
public final class CompletionRanking {
    public static final class Candidate {
        public final String surface;
        public final List<String> readings = new ArrayList<>();
        public String reading, historyReading;
        public int exact, completion, historyRank;
        public Integer exactCost, cost;
        public Double baseDecisionMargin;
        public double[] context;
        public Candidate(String surface) { this.surface=surface; }
    }

    public static final class Rule {
        public double insertion=0.8, source_rank=1, input_bonus=.25, length_cost=.5;
        public boolean logarithmic=false;
        public double history_insertion=0, history_recency=.25, history_length=.5;
        /** Six log frequencies, two source-cost gaps per 1000, and exact-source bias. */
        public double[] weights;
        double score(Candidate c, int n, boolean allowCompletion, boolean historyActive) {
            double score=c.exact==0 ? Double.POSITIVE_INFINITY : c.exact;
            if (allowCompletion && c.completion!=0) {
                int extra=length(c.reading)-n;
                double raw=insertion+source_rank*(c.completion-1)+length_cost*(logarithmic?Math.log1p(extra):extra)-input_bonus*Math.min(n-3,5);
                score=Math.min(score,raw);
            }
            if (historyActive) {
                score=Math.min(score,history_insertion+history_recency*Math.log(c.historyRank)+history_length*(length(c.historyReading)-n));
            }
            return -score;
        }
    }

    /** All context data comes from already committed text and the fixed shared pack. */
    public static final class Context {
        final JasmineConversionTables tables;
        final int older,prev;
        final int[] chars;
        public Context(JasmineConversionTables tables,JasmineConversionDraftConverter converter,String left) {
            this(tables,converter,left,true);
        }
        Context(JasmineConversionTables tables,JasmineConversionDraftConverter converter,String left,boolean characterCounts) {
            this.tables=tables;
            var words=converter.segment(left);
            int size=words.size();
            prev=size==0?tables.getBOS():tables.id(words.get(size-1));
            older=size<2?tables.getBOS():tables.id(words.get(size-2));
            if(characterCounts) {
                int start=left.offsetByCodePoints(left.length(),-Math.min(3,length(left)));
                chars=Arrays.copyOf(left.substring(start).codePoints().map(tables::charId).toArray(),
                                    left.codePointCount(start,left.length())+1);
            } else chars=null;
        }
        public double[] features(String surface) {
            int id=tables.id(surface);
            long[] counts=new long[3];
            tables.wordTriAndBiCounts(older,prev,id,counts);
            double[] f={Math.log1p(id<0?0:tables.uni(id)),Math.log1p(counts[2]),Math.log1p(counts[0]),0,0,0};
            if(chars==null || surface.isEmpty()) return f;
            chars[chars.length-1]=tables.charId(surface.codePointAt(0));
            for(int n=2;n<=Math.min(chars.length,4);n++) {
                f[n+1]=Math.log1p(tables.charCount(chars,chars.length-n,chars.length));
            }
            return f;
        }
    }

    public static final class Ranked {
        public final Candidate candidate;
        public final double score;
        Ranked(Candidate c,double s) { candidate=c; score=s; }
    }

    private final Rule rule;
    private final LightGbmModel model;
    private final JasmineConversionTables tables;
    private final JasmineConversionDraftConverter converter;
    private final String variant;
    private final double exactBias;
    private final boolean protect;
    private final int minimum;
    private static final List<String> FEATURES=Arrays.asList(
        "exact_rank","completion_rank","input_length","completion_length","is_exact","is_completion",
        "log_uni","log_word2","log_word3","log_char2","log_char3","log_char4","left_length","pool_size",
        "exact_cost_gap","completion_cost_gap","previous_rank","rank_change","new_surface","became_exact",
        "history_rank","history_length","history_exact","exact_cost","dictionary_cost","exact_cost_per_kana",
        "dictionary_cost_per_kana","second_minus_first_exact_cost","first_minus_second_rule_score",
        "base_decision_margin","surface_length","han_fraction","hiragana_fraction","katakana_fraction",
        "latin_digit_fraction","full_reading_length","typed_fraction","exact_count","completion_count",
        "exact_and_completion","log_bigram_minus_unigram","log_trigram_minus_bigram","word_bigram_seen",
        "word_trigram_seen","has_left","sentence_start");
    private final int[] columns;
    private final boolean expanded, useStats, usePrev, traceMargin, useCharCounts, useSurfaceShape;
    private String lastInput,lastLeft;
    private Context context;
    private Map<String,int[]> previousRanks=Collections.emptyMap(), lastRanks=Collections.emptyMap();

    public CompletionRanking(Rule rule,String variant,LightGbmModel model,
                             JasmineConversionTables tables,JasmineConversionDraftConverter converter,
                             double exactBias,boolean protect,int minimum) {
        if (!Arrays.asList("A","B","B+","C","D0","D1").contains(variant)) throw new IllegalArgumentException(variant);
        this.rule=rule;this.variant=variant;this.model=model;this.tables=tables;this.converter=converter;
        this.exactBias=exactBias;this.protect=protect;this.minimum=minimum;
        if (variant.equals("B+") && (rule.weights==null || rule.weights.length!=9))
            throw new IllegalArgumentException("expected nine additive B+ coefficients");
        List<String> names=model==null?Collections.emptyList():model.getFeatureNames();
        columns=new int[names.size()];
        boolean extra=false, stats=variant.equals("B+"), prev=false, shape=false;
        boolean charCounts=variant.equals("B+") && (rule.weights[3]!=0 || rule.weights[4]!=0 || rule.weights[5]!=0);
        for(int i=0;i<names.size();i++) {
            int j=FEATURES.indexOf(names.get(i));
            if(j<0 || names.indexOf(names.get(i))!=i) throw new IllegalArgumentException("unexpected feature "+names.get(i));
            columns[i]=j;
            extra |= j>=23;
            stats |= j>=6 && j<=11 || j>=40 && j<=43;
            charCounts |= j>=9 && j<=11;
            shape |= j>=30 && j<=34;
            prev |= j>=16 && j<=19;
        }
        if(prev && !variant.equals("D1")) throw new IllegalArgumentException("previous-key features require D1");
        expanded=extra; useStats=stats; usePrev=prev; traceMargin=names.contains("base_decision_margin");
        useCharCounts=charCounts; useSurfaceShape=shape;
    }

    private static int length(String s) { return s.codePointCount(0,s.length()); }

    public boolean requiresDecisionMargin() { return traceMargin; }

    private static boolean within(int cp,int low,int high) { return cp>=low && cp<=high; }

    private static void surfaceFeatures(double[] x,String surface) {
        int size=length(surface);
        x[30]=size;
        for(int i=0;i<surface.length();) {
            int c=surface.codePointAt(i);
            i+=Character.charCount(c);
            if(within(c,0x3400,0x4dbf)||within(c,0x4e00,0x9fff)||within(c,0xf900,0xfaff)||within(c,0x20000,0x2fa1f)||within(c,0x30000,0x323af)) x[31]++;
            else if(within(c,0x3040,0x309f)) x[32]++;
            else if(within(c,0x30a0,0x30ff)||within(c,0xff66,0xff9f)) x[33]++;
            else if(within(c,'a','z')||within(c,'A','Z')||within(c,'0','9')||within(c,0xff10,0xff19)||within(c,0xff21,0xff3a)||within(c,0xff41,0xff5a)) x[34]++;
        }
        for(int j=31;j<=34;j++) x[j]/=Math.max(1,size);
    }

    private static long exactPriority(Candidate c,String text) {
        if(c.exact>0) return c.exact;
        if(c.historyRank>0 && text.equals(c.historyReading)) return (1L<<32)+c.historyRank;
        return Long.MAX_VALUE;
    }

    /** Call on commit, delete, cursor movement, or any external editing-state change. */
    public void reset() {
        previousRanks=Collections.emptyMap(); lastRanks=Collections.emptyMap();
        lastInput=null; lastLeft=null; context=null;
    }

    public List<Ranked> rank(String left,String text,List<Candidate> observed) {
        if(text.isEmpty()) {reset();return Collections.emptyList();}
        if(!text.equals(lastInput) || !left.equals(lastLeft)) {
            if(left.equals(lastLeft) && text.substring(0,text.offsetByCodePoints(text.length(),-1)).equals(lastInput))
                previousRanks=lastRanks;
            else reset();
            lastInput=text; lastLeft=left;
        }
        int n=length(text);
        boolean allow=n>=minimum;
        if(useStats && context==null) context=new Context(tables,converter,left,useCharCounts);
        List<Candidate> pool=new ArrayList<>();
        int minExact=Integer.MAX_VALUE,minCost=Integer.MAX_VALUE,exactCount=0,completionCount=0;
        Candidate first=null, second=null;
        for(Candidate c:observed) {
            if(c.exact==0 && !(allow && c.completion!=0) && !(c.historyRank>0 && (allow||text.equals(c.historyReading)))) continue;
            if(variant.equals("A") && c.exact==0) continue;
            pool.add(c);
            if(c.exact>0) {
                minExact=Math.min(minExact,c.exactCost);
                exactCount++;
                if(first==null || c.exact<first.exact) {second=first; first=c;}
                else if(second==null || c.exact<second.exact) second=c;
            }
            if(allow && c.completion>0) {minCost=Math.min(minCost,c.cost);completionCount++;}
        }
        List<Ranked> baseline=new ArrayList<>();
        for(Candidate c:pool) {
            boolean hist=c.historyRank>0 && (allow||text.equals(c.historyReading));
            baseline.add(new Ranked(c,variant.equals("A") ? -c.exact : rule.score(c,n,allow,hist)));
        }
        Comparator<Ranked> descending=(a,b)->Double.compare(b.score,a.score);
        baseline.sort(descending);
        List<Ranked> result=baseline;
        if(variant.equals("B+")) {
            result=new ArrayList<>();
            for(Candidate c:pool) {
                boolean hist=c.historyRank>0 && (allow||text.equals(c.historyReading));
                double[] f=context.features(c.surface);
                double score=rule.score(c,n,allow,hist);
                for(int i=0;i<6;i++) score+=rule.weights[i]*(float)f[i];
                if(c.exact>0) score+=rule.weights[6]*((c.exactCost-minExact)/1000f)+rule.weights[8];
                if(allow && c.completion>0) score+=rule.weights[7]*((c.cost-minCost)/1000f);
                result.add(new Ranked(c,score));
            }
            result.sort(descending);
        } else if(model!=null) {
            Map<String,int[]> current=new HashMap<>();
            if(usePrev) {
                for(int i=0;i<baseline.size();i++) {
                    Candidate c=baseline.get(i).candidate;
                    current.put(c.surface,new int[]{i+1,allow?c.completion:0,c.exact});
                }
            }
            result=new ArrayList<>();
            double scoreGap=Double.NaN;
            if(expanded && second!=null)
                scoreGap=rule.score(first,n,allow,first.historyRank>0 && (allow||text.equals(first.historyReading)))
                        -rule.score(second,n,allow,second.historyRank>0 && (allow||text.equals(second.historyReading)));
            double[] x=new double[expanded?FEATURES.size():23];
            double[] selected=new double[columns.length];
            for(Candidate c:pool) {
                int e=c.exact,p=allow?c.completion:0;
                x[0]=e==0?Double.NaN:e; x[1]=p==0?Double.NaN:p;
                x[2]=n; x[3]=p==0?0:length(c.reading)-n; x[4]=e>0?1:0; x[5]=p>0?1:0;
                if(useStats) System.arraycopy(context.features(c.surface),0,x,6,6);
                x[12]=length(left);x[13]=pool.size();
                x[14]=e==0?Double.NaN:c.exactCost-minExact;
                x[15]=p==0?Double.NaN:c.cost-minCost;
                if(usePrev) {
                    int[] prev=previousRanks.get(c.surface);
                    x[16]=prev==null?Double.NaN:prev[0];
                    x[17]=prev==null?Double.NaN:prev[0]-current.get(c.surface)[0];
                    x[18]=prev==null?1:0;
                    x[19]=prev!=null && prev[1]>0 && prev[2]==0 && e>0?1:0;
                }
                boolean hist=c.historyRank>0 && (allow||text.equals(c.historyReading));
                x[20]=hist?c.historyRank:Double.NaN;
                x[21]=hist?length(c.historyReading)-n:0;
                x[22]=hist && x[21]==0?1:0;
                if(expanded) {
                    int full=p==0?n:length(c.reading);
                    x[23]=e==0?Double.NaN:c.exactCost; x[24]=p==0?Double.NaN:c.cost;
                    x[25]=x[23]/n; x[26]=x[24]/full;
                    x[27]=second==null?Double.NaN:second.exactCost-first.exactCost; x[28]=scoreGap;
                    x[29]=first!=null && first.baseDecisionMargin!=null?first.baseDecisionMargin:Double.NaN;
                    if(useSurfaceShape) { Arrays.fill(x,31,35,0); surfaceFeatures(x,c.surface); }
                    x[35]=full;x[36]=(double)n/full;x[37]=exactCount;x[38]=completionCount;x[39]=e>0 && p>0?1:0;
                    x[40]=x[7]-x[6];x[41]=x[8]-x[7];x[42]=x[7]>0?1:0;x[43]=x[8]>0?1:0;
                    x[44]=left.isEmpty()?0:1;x[45]=left.isEmpty() || "。！？!?\n".indexOf(left.codePointBefore(left.length()))>=0?1:0;
                }
                for(int i=0;i<columns.length;i++) selected[i]=(float)x[columns[i]];
                result.add(new Ranked(c,model.rawScore(selected)+(e>0?exactBias:0)));
            }
            result.sort(descending);
            if(usePrev) lastRanks=current;
        }
        if(protect && result.size()>3) {
            boolean any=false;
            for(int i=0;i<3;i++) if(exactPriority(result.get(i).candidate,text)<Long.MAX_VALUE) any=true;
            if(!any) {
                int best=-1;
                long bestPriority=Long.MAX_VALUE;
                for(int i=3;i<result.size();i++) {
                    long priority=exactPriority(result.get(i).candidate,text);
                    if(priority<bestPriority) {best=i; bestPriority=priority;}
                }
                if(best>=0) result.add(2,result.remove(best));
            }
        }
        return result;
    }
}
