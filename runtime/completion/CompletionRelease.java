package net.pakutoma.jasmine.completion;

import com.google.gson.Gson;
import com.google.gson.JsonParser;
import com.google.gson.JsonObject;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Locale;
import net.pakutoma.jasmine.converter.jasmine_conversion.JasmineConversionDraftConverter;
import net.pakutoma.jasmine.converter.jasmine_conversion.JasmineConversionTables;
import net.pakutoma.jasmine.converter.jasmine_conversion.LightGbmModel;

/** Opens the selected candidate-strip policy. Load once when the shared phone pack opens. */
public final class CompletionRelease {
    private CompletionRelease() {}

    public static CompletionRanking open(File selection,JasmineConversionTables tables,
                                         JasmineConversionDraftConverter converter) throws IOException {
        try (var in=new InputStreamReader(new FileInputStream(selection),StandardCharsets.UTF_8)) {
            return fromSpec(JsonParser.parseReader(in).getAsJsonObject(),selection.getAbsoluteFile().getParentFile(),tables,converter);
        }
    }

    public static CompletionRanking fromSpec(JsonObject spec,File directory,JasmineConversionTables tables,
                                             JasmineConversionDraftConverter converter) throws IOException {
        String method=spec.get("method").getAsString();
        var rule=new Gson().fromJson(spec.get("rule"),CompletionRanking.Rule.class);
        if(method.equals("B+")) rule.weights=new Gson().fromJson(spec.get("weights"),double[].class);
        LightGbmModel model=null;
        if(!method.equals("A") && !method.equals("B") && !method.equals("B+")) {
            String rel=spec.get("model").getAsString();
            File baseDir=directory.getCanonicalFile();
            File weights=new File(baseDir,rel).getCanonicalFile();
            if(new File(rel).isAbsolute() || !weights.toPath().startsWith(baseDir.toPath()))
                throw new IOException("completion model path escapes release directory: "+rel);
            if(!sha256(weights).equalsIgnoreCase(spec.get("model_sha256").getAsString()))
                throw new IOException("completion model digest differs from release selection");
            model=new LightGbmModel(weights);
        }
        return new CompletionRanking(rule,method,model,tables,converter,spec.get("bias").getAsDouble(),
                                     spec.get("reserve").getAsBoolean(),spec.get("minimum").getAsInt());
    }

    private static String sha256(File file) throws IOException {
        try(var input=new FileInputStream(file)) {
            MessageDigest digest=MessageDigest.getInstance("SHA-256");
            byte[] buf=new byte[32768];
            int n;
            while((n=input.read(buf))!=-1) digest.update(buf,0,n);
            var hex=new StringBuilder(64);
            for(byte b:digest.digest()) hex.append(String.format(Locale.ROOT,"%02x",b & 255));
            return hex.toString();
        } catch(NoSuchAlgorithmException e) {
            throw new AssertionError(e);
        }
    }
}
