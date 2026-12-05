import com.google.gson.*;
import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.util.*;
import kotlin.jvm.functions.Function2;
import net.pakutoma.jasmine.completion.CompletionRanking;
import net.pakutoma.jasmine.completion.CompletionRelease;
import net.pakutoma.jasmine.completion.PhoneSuggestions;
import net.pakutoma.jasmine.completion.CompletionRanking.Candidate;
import net.pakutoma.jasmine.completion.CompletionRanking.Context;
import net.pakutoma.jasmine.converter.jasmine_conversion.*;

/** JVM adapter to the actual Jasmine phone converter and pack. Each line is a commit. */
public class CompletionCandidates {
    static final Gson JSON = new Gson();
    final JasmineConversionTables tables;
    final JasmineConversionDraftConverter converter;
    final LightGbmModel baseModel;
    final Function2<Integer, Integer, Integer> connection;
    final PhoneSuggestions suggestions;
    long exactNs, featureNs, groups, rows;
    final LinkedHashMap<List<String>,Boolean> history = new LinkedHashMap<>(128, 0.75f, true);
    String document;

    CompletionCandidates(Path packed, Path model, Path conn) throws IOException {
        tables = new JasmineConversionTables(packed.toFile());
        baseModel = new LightGbmModel(model.toFile());
        converter = new JasmineConversionDraftConverter(tables, baseModel);
        int size = JsonParser.parseString(Files.readString(conn.resolveSibling("connection.json")))
                .getAsJsonObject().get("size").getAsInt();
        var matrix = ByteBuffer.wrap(Files.readAllBytes(conn)).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer();
        if ((long) size * size != matrix.capacity()) throw new IOException("connection matrix size mismatch");
        connection = (r,l) -> matrix.get(r * size + l);
        suggestions = new PhoneSuggestions(converter,connection,baseModel);
    }

    static String str(JsonObject o, String k) { return o.get(k).getAsString(); }
    static int num(JsonObject o, String k) { return o.get(k).getAsInt(); }
    // Consume a completed cold pool without re-running either candidate generator.
    // Only earlier word commitments in the same document enter the 64-entry LRU.
    void fillHistory(JsonObject t) {
        String id = str(t,"id");
        String doc = id.substring(0,id.lastIndexOf(':'));
        if (!doc.equals(document)) { history.clear(); document = doc; }
        List<String> committed = List.of(str(t,"reading"),str(t,"surface"));
        t.addProperty("seenBefore",history.containsKey(committed));
        var recent = new ArrayList<>(history.keySet());
        Collections.reverse(recent);
        String left = str(t,"left");
        Context context = new Context(tables,converter,left);
        for (var node : t.getAsJsonArray("steps")) {
            var step = node.getAsJsonObject();
            var candidates = step.getAsJsonArray("candidates");
            String input = str(step,"input");
            var bySurface = new HashMap<String,JsonObject>();
            for (var c : candidates) bySurface.put(str(c.getAsJsonObject(),"surface"),c.getAsJsonObject());
            int matched = 0;
            for (int i=0; i<recent.size() && matched<4; i++) {
                var entry = recent.get(i);
                String reading = entry.get(0), surface = entry.get(1);
                if (!reading.startsWith(input) || (input.length()<2 && !reading.equals(input))) continue;
                JsonObject c = bySurface.get(surface);
                if (c!=null && c.has("historyRank") && num(c,"historyRank")>0) continue;
                if (c==null) {
                    var extra = new Candidate(surface);
                    extra.context = context.features(surface);
                    c = JSON.toJsonTree(extra).getAsJsonObject();
                    candidates.add(c);
                    bySurface.put(surface,c);
                }
                c.addProperty("historyRank",i+1);
                c.addProperty("historyReading",reading);
                matched++;
            }
        }
        history.put(committed,true);
        if (history.size()>64) history.remove(history.keySet().iterator().next());
    }

    static final class Input {
        final String text;
        final List<JasmineConversionDraftConverter.Word> lattice=new ArrayList<>();
        final List<PhoneSuggestions.DictionaryHit> hits=new ArrayList<>();
        Input(JsonObject step) {
            text=str(step,"input");
            for(var word:step.remove("words").getAsJsonArray()) {
                var w=word.getAsJsonObject();
                lattice.add(new JasmineConversionDraftConverter.Word(num(w,"i"),num(w,"n"),str(w,"s"),
                        num(w,"l"),num(w,"r"),num(w,"c")));
            }
            for(var hit:step.remove("completions").getAsJsonArray()) {
                var h=hit.getAsJsonObject();
                hits.add(new PhoneSuggestions.DictionaryHit(str(h,"surface"),str(h,"reading"),num(h,"cost")));
            }
        }
    }

    void fill(JsonObject t,CompletionRanking ranking,boolean confidence) {
        converter.clearDecisionCache();
        String left = str(t,"left");
        long t0 = System.nanoTime();
        Context context = ranking==null?new Context(tables,converter,left):null;
        if(ranking!=null) ranking.reset();
        featureNs += System.nanoTime()-t0;
        for (var value : t.getAsJsonArray("steps")) {
            var step = value.getAsJsonObject();
            Input frame=new Input(step);
            String input=frame.text;
            var lattice=frame.lattice;
            var hits=frame.hits;
            if(ranking!=null) {
                JsonArray shown=new JsonArray();
                for(var result:suggestions.suggest(ranking,left,input,lattice,hits)) shown.add(result.candidate.surface);
                step.add("candidates",shown);
                step.remove("generated_pair"); step.remove("capped_pair");
                continue;
            }
            t0 = System.nanoTime();
            var margin = confidence ? new PhoneSuggestions.DecisionMargin(baseModel) : null;
            var paths = suggestions.exactPaths(left,input,lattice,margin);
            exactNs += System.nanoTime()-t0;
            t0 = System.nanoTime();
            var pool = suggestions.candidates(paths,hits);
            if (margin != null && !pool.isEmpty() && pool.get(0).exact == 1)
                pool.get(0).baseDecisionMargin = margin.value();
            for (var c : pool) c.context = context.features(c.surface);
            featureNs += System.nanoTime()-t0;
            var candidates=JSON.toJsonTree(pool).getAsJsonArray();
            // A missing historyRank and zero are equivalent. Preserve the archived cold JSON format.
            for(var c:candidates) c.getAsJsonObject().remove("historyRank");
            step.add("candidates",candidates);
            groups++;
            rows += pool.size();
        }
    }

    public static void main(String[] args) throws Exception {
        if(args.length!=5 && !(args.length==6 && (args[5].equals("history") || args[5].equals("confidence"))) && !(args.length==7 && args[5].equals("suggest")))
            throw new IllegalArgumentException("pack model connection.bin input.jsonl output.jsonl [history | confidence | suggest release.json]");
        var run = new CompletionCandidates(Path.of(args[0]),Path.of(args[1]),Path.of(args[2]));
        CompletionRanking ranking=null;
        if(args.length==7) {
            ranking=CompletionRelease.open(new File(args[6]),run.tables,run.converter);
        }
        Path output=Path.of(args[4]).toAbsolutePath();
        if(Files.exists(output)) throw new FileAlreadyExistsException(output.toString());
        Path partial=Files.createTempFile(output.getParent(),".completion-pool-",".partial");
        try {
          try(var in = Files.newBufferedReader(Path.of(args[3]));
              var out = Files.newBufferedWriter(partial)) {
            String line;
            while ((line=in.readLine())!=null) {
                var target = JsonParser.parseString(line).getAsJsonObject();
                if (args.length==6 && args[5].equals("history")) {
                    if (!str(target,"kind").equals("word")) continue;
                    run.fillHistory(target);
                } else {
                    run.fill(target,ranking,args.length==6 && args[5].equals("confidence"));
                    if(ranking!=null) {
                        var shown=new JsonObject();
                        shown.add("id",target.get("id"));
                        shown.add("steps",target.get("steps"));
                        target=shown;
                    }
                }
                out.write(JSON.toJson(target)); out.newLine();
            }
          }
          Files.move(partial,output);
        } finally { Files.deleteIfExists(partial); }
        System.err.printf(Locale.ROOT,"groups=%d rows=%d nbest_s=%.3f features_s=%.3f%n",
                run.groups,run.rows,run.exactNs*1e-9,run.featureNs*1e-9);
    }
}
