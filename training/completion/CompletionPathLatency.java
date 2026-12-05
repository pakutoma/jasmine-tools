import com.google.gson.*;
import java.io.*;
import java.nio.file.*;
import java.util.*;
import net.pakutoma.jasmine.completion.*;
import net.pakutoma.jasmine.converter.jasmine_conversion.*;

/** Includes conversion, any optional base-model confidence trace, pooling and ranking. */
public final class CompletionPathLatency {
    static final class Frame {
        final boolean reset;
        final String left;
        final CompletionCandidates.Input input;
        Frame(boolean reset,String left,JsonObject step) {
            this.reset=reset; this.left=left; input=new CompletionCandidates.Input(step);
        }
    }
    static final class Policy {
        final String name;
        final JasmineConversionDraftConverter converter;
        final CompletionRanking ranking;
        final PhoneSuggestions suggestions;
        final long[] elapsed;
        Policy(String name,JsonObject config,File folder,CompletionCandidates data,int samples) throws IOException {
            this.name=name;
            converter=new JasmineConversionDraftConverter(data.tables,data.baseModel);
            ranking=CompletionRelease.fromSpec(config,folder,data.tables,converter);
            suggestions=new PhoneSuggestions(converter,data.connection,data.baseModel);
            elapsed=new long[samples];
        }
    }
    public static void main(String[] args) throws Exception {
        if(args.length!=6) throw new IllegalArgumentException("pack bundle connection.bin lattices passes orderOutput");
        Path pack=Path.of(args[0]),dir=Path.of(args[1]);
        int passes=Integer.parseInt(args[4]);
        var data=new CompletionCandidates(pack,pack.resolve("model.txt"),Path.of(args[2]));
        var frames=new ArrayList<Frame>();
        try(var stream=Files.newBufferedReader(Path.of(args[3]))) {
            String line;
            while((line=stream.readLine())!=null) {
                var t=JsonParser.parseString(line).getAsJsonObject();
                boolean first=true;
                for(var s:t.getAsJsonArray("steps")) {
                    frames.add(new Frame(first,t.get("left").getAsString(),s.getAsJsonObject()));
                    first=false;
                }
            }
        }
        if(frames.isEmpty()||passes<1) throw new IllegalArgumentException("empty measurement");
        var spec=CompletionLatency.readJson(dir.resolve("comparison.json").toFile()).getAsJsonObject("policies");
        var methods=new ArrayList<Policy>();
        for(var entry:spec.entrySet())
            methods.add(new Policy(entry.getKey(),entry.getValue().getAsJsonObject(),dir.toFile(),data,passes*frames.size()));
        if(!methods.get(0).name.equals("B")) throw new IllegalArgumentException("expected B reference");
        try(var parity=Files.newBufferedWriter(Path.of(args[5]))) {
            for(int pass=-1;pass<passes;pass++) for(int i=0;i<frames.size();i++) {
                var f=frames.get(i);
                JsonObject orders=pass==0?new JsonObject():null;
                for(int j=0;j<methods.size();j++) {
                    Policy m=methods.get((i+pass+1+j)%methods.size());
                    if(f.reset) {m.converter.clearDecisionCache();m.ranking.reset();}
                    long start=System.nanoTime();
                    var shown=m.suggestions.suggest(m.ranking,f.left,f.input.text,f.input.lattice,f.input.hits);
                    long elapsed=System.nanoTime()-start;
                    if(pass>=0) m.elapsed[pass*frames.size()+i]=elapsed;
                    if(orders!=null) {
                        var values=new JsonArray();
                        for(var c:shown) values.add(c.candidate.surface);
                        orders.add(m.name,values);
                    }
                }
                if(orders!=null) {parity.write(orders.toString());parity.newLine();}
            }
        }
        var results=new JsonObject();
        for(var m:methods) {
            var delta=m.elapsed.clone();
            for(int i=0;i<delta.length;i++) delta[i]-=methods.get(0).elapsed[i];
            var times=m.elapsed.clone();
            Arrays.sort(times);Arrays.sort(delta);
            var out=new JsonObject();
            out.addProperty("n",times.length);
            out.addProperty("trace",m.ranking.requiresDecisionMargin());
            out.addProperty("p50_ns",CompletionLatency.quantile(times,.5));
            out.addProperty("p95_ns",CompletionLatency.quantile(times,.95));
            out.addProperty("paired_extra_p50_ns",CompletionLatency.quantile(delta,.5));
            out.addProperty("paired_extra_p95_ns",CompletionLatency.quantile(delta,.95));
            long[] repeatDelta=new long[passes], medianDelta=new long[frames.size()];
            for(int i=0;i<frames.size();i++) {
                for(int p=0;p<passes;p++) {
                    int n=p*frames.size()+i;
                    repeatDelta[p]=m.elapsed[n]-methods.get(0).elapsed[n];
                }
                Arrays.sort(repeatDelta);
                medianDelta[i]=CompletionLatency.quantile(repeatDelta,.5);
            }
            Arrays.sort(medianDelta);
            out.addProperty("per_frame_median_extra_p50_ns",CompletionLatency.quantile(medianDelta,.5));
            out.addProperty("per_frame_median_extra_p95_ns",CompletionLatency.quantile(medianDelta,.95));
            results.add(m.name,out);
        }
        System.out.println(results);
    }
}
