import com.google.gson.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import net.pakutoma.jasmine.completion.CompletionRanking;
import net.pakutoma.jasmine.completion.CompletionRelease;
import net.pakutoma.jasmine.converter.jasmine_conversion.*;

/** Runs the production reranker on the host JVM or Android ART without installing an IME. */
public final class CompletionLatency {
    static final Gson JSON = new Gson();
    static final class Frame {
        final String left,text; final List<CompletionRanking.Candidate> candidates; final boolean reset;
        Frame(String left,String text,List<CompletionRanking.Candidate> c,boolean reset) {
            this.left=left;this.text=text;this.candidates=c;this.reset=reset;
        }
    }
    static final class Runner {
        final String method;
        final CompletionRanking engine;
        final long[] ns;
        Runner(String method,CompletionRanking engine,int n) { this.method=method;this.engine=engine;this.ns=new long[n]; }
    }

    static JsonObject readJson(File f) throws IOException {
        try(Reader r=new InputStreamReader(new FileInputStream(f),StandardCharsets.UTF_8)) {
            return JsonParser.parseReader(r).getAsJsonObject();
        }
    }
    static List<Frame> frames(File f) throws IOException {
        List<Frame> result=new ArrayList<>();
        try(var r=new BufferedReader(new InputStreamReader(new FileInputStream(f),StandardCharsets.UTF_8))) {
            String line;
            while((line=r.readLine())!=null) {
                JsonObject t=JsonParser.parseString(line).getAsJsonObject();
                boolean reset=true;
                for(var step:t.getAsJsonArray("steps")) {
                    var obj=step.getAsJsonObject();
                    var list=new ArrayList<CompletionRanking.Candidate>();
                    for(var elem:obj.getAsJsonArray("candidates")) {
                        var c=JSON.fromJson(elem,CompletionRanking.Candidate.class);
                        c.context=null; // Measure actual pack lookups from the current left context.
                        list.add(c);
                    }
                    result.add(new Frame(t.get("left").getAsString(),obj.get("input").getAsString(),list,reset));
                    reset=false;
                }
            }
        }
        return result;
    }
    static long quantile(long[] values,double p) {
        return values[(int)Math.ceil(p*values.length)-1];
    }

    static long[] verifyRedraw(CompletionRanking engine, List<Frame> frames) {
        long[] nanos=new long[frames.size()];
        int index=0;
        for (Frame f : frames) {
            if (f.reset) engine.reset();
            var first = engine.rank(f.left, f.text, f.candidates);
            long start=System.nanoTime();
            var redraw = engine.rank(f.left, f.text, f.candidates);
            nanos[index++]=System.nanoTime()-start;
            if (first.size() != redraw.size()) throw new IllegalStateException("candidate count changed on redraw");
            for (int i = 0; i < first.size(); i++) {
                var a = first.get(i);
                var b = redraw.get(i);
                if (!a.candidate.surface.equals(b.candidate.surface) || Double.compare(a.score,b.score) != 0)
                    throw new IllegalStateException("redraw changed ranking for " + f.text + " at rank " + (i+1));
            }
        }
        Arrays.sort(nanos);
        return nanos;
    }
    public static void main(String[] args) throws Exception {
        if(args.length!=5) throw new IllegalArgumentException("pack configDirectory pool iterations parityOut|-");
        File pack=new File(args[0]),config=new File(args[1]);
        var tables=new JasmineConversionTables(pack);
        var converter=new JasmineConversionDraftConverter(tables,new LightGbmModel(new File(pack,"model.txt")));
        var frames=frames(new File(args[2]));
        int repeat=Integer.parseInt(args[3]);
        if(frames.isEmpty() || repeat<1) throw new IllegalArgumentException("empty benchmark");
        List<Runner> runners=new ArrayList<>();
        File comparison=new File(config,"comparison.json");
        if(comparison.exists()) {
            var specs=readJson(comparison).getAsJsonObject("policies");
            for(var entry:specs.entrySet()) {
                var engine=CompletionRelease.fromSpec(entry.getValue().getAsJsonObject(),config,tables,converter);
                runners.add(new Runner(entry.getKey(),engine,frames.size()*repeat));
            }
            if(!runners.get(0).method.equals("B")) throw new IllegalArgumentException("first latency reference must be B");
        } else {
          var spec=readJson(new File(config,"operating-points.json"));
          var b=spec.getAsJsonObject("B");
          var rule=JSON.fromJson(b.getAsJsonObject("rule"),CompletionRanking.Rule.class);
          for(String method:new String[]{"B","C","D0","D1"}) {
            var cfg=method.equals("B")?b:spec.getAsJsonObject("models").getAsJsonObject(method);
            var model=method.equals("B")?null:new LightGbmModel(new File(new File(config,"models"),cfg.get("model").getAsString()));
            var engine=new CompletionRanking(rule,method,model,tables,converter,model==null?0:cfg.get("bias").getAsDouble(),
                                             cfg.get("reserve").getAsBoolean(),3);
            runners.add(new Runner(method,engine,frames.size()*repeat));
          }
        }
        var parity=args[4].equals("-")?null:new BufferedWriter(new OutputStreamWriter(new FileOutputStream(args[4]),StandardCharsets.UTF_8));
        try {
            for(int pass=-1;pass<repeat;pass++) {
                for(int i=0;i<frames.size();i++) {
                    Frame f=frames.get(i);
                    var compare=pass==0 && parity!=null?new JsonObject():null;
                    for(int j=0;j<runners.size();j++) {
                        Runner r=runners.get((i+j)%runners.size());
                        if(f.reset) r.engine.reset();
                        long start=System.nanoTime();
                        var ranked=r.engine.rank(f.left,f.text,f.candidates);
                        long elapsed=System.nanoTime()-start;
                        if(pass>=0) r.ns[pass*frames.size()+i]=elapsed;
                        if(compare!=null) {
                            JsonArray surfaces=new JsonArray();
                            for(var c:ranked) surfaces.add(c.candidate.surface);
                            compare.add(r.method,surfaces);
                        }
                    }
                    if(compare!=null) {parity.write(JSON.toJson(compare));parity.newLine();}
                }
            }
        } finally {if(parity!=null) parity.close();}
        JsonObject out=new JsonObject();
        for(Runner r:runners) {
            long[] paired=new long[r.ns.length],sort=r.ns.clone();
            for(int i=0;i<paired.length;i++) paired[i]=r.ns[i]-runners.get(0).ns[i];
            Arrays.sort(sort);Arrays.sort(paired);
            JsonObject res=new JsonObject();
            res.addProperty("n",sort.length);
            res.addProperty("p50_ns",quantile(sort,.5));res.addProperty("p95_ns",quantile(sort,.95));
            res.addProperty("paired_extra_p50_ns",quantile(paired,.5));res.addProperty("paired_extra_p95_ns",quantile(paired,.95));
            if (r.method.equals("D1") || comparison.exists()) {
                long[] redraw=verifyRedraw(r.engine, frames);
                res.addProperty("redraw_frames_verified", frames.size());
                res.addProperty("redraw_p50_ns",quantile(redraw,.5));
                res.addProperty("redraw_p95_ns",quantile(redraw,.95));
            }
            out.add(r.method,res);
        }
        System.out.println(JSON.toJson(out));
    }
}
